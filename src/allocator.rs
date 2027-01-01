use core::alloc::{GlobalAlloc, Layout};
use core::ptr::{self, NonNull};
use linked_list_allocator::Heap;
use spin::Mutex;
use x86_64::{
    instructions::interrupts,
    structures::paging::{
        mapper::MapToError, FrameAllocator, Mapper, Page, PageTableFlags, Size4KiB,
    },
    VirtAddr,
};

pub const HEAP_START: usize = 0x_4444_4444_0000;
// Model weights load onto the heap in full (TinyLlama-1.1B-q8 is ~1.17 GB of
// weights plus a ~92 MB KV cache), on top of the desktop's backbuffer.
// QEMU runs with -m 4G (see Cargo.toml); bootloader 0.9 handles this fine
// because `map_physical_memory` is enabled and frames come from the boot
// memory map — no migration needed (LLM stage 3 / Phase 3 diagnosis).
pub const HEAP_SIZE: usize = 2048 * 1024 * 1024; // 2 GiB
// Mapping all 64K pages takes seconds under TCG, so boot only maps this
// much up front (plenty for the desktop) and `extend_heap` maps the rest
// after the desktop is already on screen.
pub const HEAP_INITIAL: usize = 8 * 1024 * 1024; // 8 MiB

/// A `linked_list_allocator` heap whose lock is only ever taken with
/// interrupts disabled (same rule as the DESKTOP lock, gotcha #22).
///
/// Both sides of the kernel allocate: the main thread (LLM job, fs sync) and
/// the interrupt handlers (the compositor grows its dirty-rect `Vec` every
/// frame, the terminal its input `String`/history on every keypress). With a
/// plain spinlock, an IRQ that fires while the main thread is inside the
/// allocator spins for a lock the preempted thread can no longer release —
/// and since the handler never sends its EOI, every later IRQ is blocked too:
/// the machine dies with the last frame still on screen.
///
/// `llm stop` on a chat model hit this every time: dropping the session frees
/// the ~49k vocabulary entries one by one, so the main thread sits inside the
/// allocator long enough that a 60 Hz timer tick is certain to land there.
struct IrqSafeHeap(Mutex<Heap>);

impl IrqSafeHeap {
    const fn empty() -> IrqSafeHeap {
        IrqSafeHeap(Mutex::new(Heap::empty()))
    }

    /// The only place the heap lock is ever taken.
    fn with<R>(&self, f: impl FnOnce(&mut Heap) -> R) -> R {
        interrupts::without_interrupts(|| f(&mut self.0.lock()))
    }
}

unsafe impl GlobalAlloc for IrqSafeHeap {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        self.with(|heap| match heap.allocate_first_fit(layout) {
            Ok(ptr) => ptr.as_ptr(),
            Err(()) => ptr::null_mut(),
        })
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        self.with(|heap| unsafe { heap.deallocate(NonNull::new_unchecked(ptr), layout) });
    }
}

#[global_allocator]
static ALLOCATOR: IrqSafeHeap = IrqSafeHeap::empty();

fn map_range(
    start: usize,
    size: usize,
    mapper: &mut impl Mapper<Size4KiB>,
    frame_allocator: &mut impl FrameAllocator<Size4KiB>,
) -> Result<(), MapToError<Size4KiB>> {
    let page_range = {
        let range_start = VirtAddr::new(start as u64);
        let range_end = range_start + size as u64 - 1u64;
        let start_page = Page::containing_address(range_start);
        let end_page = Page::containing_address(range_end);
        Page::range_inclusive(start_page, end_page)
    };

    for page in page_range {
        let frame = frame_allocator
            .allocate_frame()
            .ok_or(MapToError::FrameAllocationFailed)?;
        let flags = PageTableFlags::PRESENT | PageTableFlags::WRITABLE;
        unsafe {
            mapper.map_to(page, frame, flags, frame_allocator)?.flush();
        }
    }
    Ok(())
}

/// Maps the first chunk of the heap and hands it to the global allocator —
/// enough for the desktop, fast enough not to delay boot.
pub fn init_heap(
    mapper: &mut impl Mapper<Size4KiB>,
    frame_allocator: &mut impl FrameAllocator<Size4KiB>,
) -> Result<(), MapToError<Size4KiB>> {
    map_range(HEAP_START, HEAP_INITIAL, mapper, frame_allocator)?;
    ALLOCATOR.with(|heap| unsafe { heap.init(HEAP_START as *mut u8, HEAP_INITIAL) });
    Ok(())
}

/// Maps the rest of the heap (for LLM model weights). Called after
/// `desktop::init()`, so the slow part happens behind a visible desktop —
/// interrupts are already enabled and keep the UI ticking meanwhile.
pub fn extend_heap(
    mapper: &mut impl Mapper<Size4KiB>,
    frame_allocator: &mut impl FrameAllocator<Size4KiB>,
) -> Result<(), MapToError<Size4KiB>> {
    map_range(
        HEAP_START + HEAP_INITIAL,
        HEAP_SIZE - HEAP_INITIAL,
        mapper,
        frame_allocator,
    )?;
    // The new pages sit directly after the current heap end, which is what
    // `extend` requires (one contiguous region).
    ALLOCATOR.with(|heap| unsafe { heap.extend(HEAP_SIZE - HEAP_INITIAL) });
    Ok(())
}
