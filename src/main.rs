#![no_std]
#![no_main]
#![feature(abi_x86_interrupt)]

extern crate alloc;

mod allocator;
mod ata;
mod desktop;
mod font;
mod fs;
mod gdt;
mod interrupts;
mod llm;
mod llmdisk;
mod memory;
mod mouse;
mod pit;
mod shell;
mod vga;
mod vga_buffer;

use alloc::boxed::Box;
use bootloader::{entry_point, BootInfo};
use core::panic::PanicInfo;
use x86_64::VirtAddr;

entry_point!(kernel_main);

#[panic_handler]
fn panic(info: &PanicInfo) -> ! {
    if vga::in_graphics_mode() {
        // println! writes to the text buffer, which is invisible in graphics
        // mode — draw the message directly to the screen instead.
        vga::panic_print(format_args!("{}", info));
    } else {
        println!("{}", info);
    }
    loop {}
}

fn kernel_main(boot_info: &'static BootInfo) -> ! {
    println!("Hello World!");
    println!("VGA driver online: line wrap + scrolling.");

    gdt::init();
    interrupts::init_idt();
    println!("GDT + IDT loaded (double faults now use a dedicated IST stack).");

    pit::init();
    interrupts::init_pics_and_enable();
    println!("PIC remapped, timer at {} Hz, interrupts enabled.", pit::FREQUENCY);

    let phys_mem_offset = VirtAddr::new(boot_info.physical_memory_offset);
    let mut mapper = unsafe { memory::init(phys_mem_offset) };
    let mut frame_allocator = unsafe { memory::BootInfoFrameAllocator::init(&boot_info.memory_map) };

    allocator::init_heap(&mut mapper, &mut frame_allocator).expect("heap initialization failed");
    println!("Heap initialized.");

    let heap_value = Box::new(41);
    println!("heap_value at {:p} = {}", heap_value, heap_value);

    // Mouse init comes this late on purpose: the desktop (which consumes the
    // mouse events) needs the heap, so data reporting must not start earlier.
    mouse::init();
    println!("PS/2 mouse initialized.");

    // The framebuffer is MMIO above physical RAM — the bootloader doesn't
    // map it, so it must be mapped before the desktop switches modes.
    vga::map_framebuffer(&mut mapper, &mut frame_allocator);
    println!("Framebuffer mapped ({}x{}).", vga::WIDTH, vga::HEIGHT);

    // Needs the heap (deserializes into Vec/String); must run before the
    // desktop so the loaded root entries get their icons.
    if fs::load() {
        println!("Filesystem loaded from fs.img.");
    } else {
        println!("No filesystem image found — starting empty.");
    }

    desktop::init();

    // The bulk of the heap (LLM model space, ~256 MiB) maps *after* the
    // desktop is visible — mapping 64K pages takes seconds under TCG and
    // would otherwise leave the user staring at the text boot screen.
    allocator::extend_heap(&mut mapper, &mut frame_allocator)
        .expect("heap extension failed");

    // Idle loop doubles as the LLM worker and the filesystem syncer: LLM
    // generation runs here one token per step, and FS changes made by the
    // input handlers get flushed to disk here — so interrupts (and the
    // 60 Hz desktop) stay live in between, and disk I/O never runs inside
    // an interrupt handler. Only halt when there is nothing to do.
    loop {
        fs::sync();
        if !llm::job::step() {
            x86_64::instructions::hlt();
        }
    }
}
