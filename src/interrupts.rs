use crate::println;
use lazy_static::lazy_static;
use pic8259::ChainedPics;
use spin::Mutex;
use x86_64::structures::idt::{InterruptDescriptorTable, InterruptStackFrame};

/// PIC 1 handles IRQs 0-7. CPU exceptions occupy 0-31, so PIC interrupts
/// are remapped to start right after them to avoid overlap.
const PIC_1_OFFSET: u8 = 32;
const PIC_2_OFFSET: u8 = PIC_1_OFFSET + 8;

lazy_static! {
    static ref PICS: Mutex<ChainedPics> =
        Mutex::new(unsafe { ChainedPics::new(PIC_1_OFFSET, PIC_2_OFFSET) });
}

#[derive(Debug, Clone, Copy)]
#[repr(u8)]
enum InterruptIndex {
    Timer = PIC_1_OFFSET,
    Keyboard,
    // IRQ 12 lives on the second PIC (IRQs 8-15).
    Mouse = PIC_1_OFFSET + 12,
}

impl InterruptIndex {
    fn as_u8(self) -> u8 {
        self as u8
    }
}

lazy_static! {
    static ref IDT: InterruptDescriptorTable = {
        let mut idt = InterruptDescriptorTable::new();
        idt.breakpoint.set_handler_fn(breakpoint_handler);
        unsafe {
            idt.double_fault
                .set_handler_fn(double_fault_handler)
                .set_stack_index(crate::gdt::DOUBLE_FAULT_IST_INDEX);
        }
        idt[InterruptIndex::Timer.as_u8()].set_handler_fn(timer_interrupt_handler);
        idt[InterruptIndex::Keyboard.as_u8()].set_handler_fn(keyboard_interrupt_handler);
        idt[InterruptIndex::Mouse.as_u8()].set_handler_fn(mouse_interrupt_handler);
        idt
    };
}

pub fn init_idt() {
    IDT.load();
}

/// Remaps the PIC and enables hardware interrupts globally.
pub fn init_pics_and_enable() {
    unsafe {
        let mut pics = PICS.lock();
        pics.initialize();
        // Unmask only what we handle: IRQ 0 (timer), 1 (keyboard),
        // 2 (cascade to the second PIC) and 12 (mouse). A masked bit = 1
        // means the IRQ is blocked.
        pics.write_masks(0b1111_1000, 0b1110_1111);
    }
    x86_64::instructions::interrupts::enable();
}

extern "x86-interrupt" fn breakpoint_handler(stack_frame: InterruptStackFrame) {
    println!("EXCEPTION: BREAKPOINT\n{:#?}", stack_frame);
}

extern "x86-interrupt" fn double_fault_handler(stack_frame: InterruptStackFrame, error_code: u64) -> ! {
    panic!("EXCEPTION: DOUBLE FAULT ({})\n{:#?}", error_code, stack_frame);
}

extern "x86-interrupt" fn timer_interrupt_handler(_stack_frame: InterruptStackFrame) {
    // The PIT is programmed to 60 Hz (see pit.rs) — every tick renders one
    // desktop frame if anything changed.
    crate::pit::on_tick();
    crate::desktop::tick();
    unsafe {
        PICS.lock().notify_end_of_interrupt(InterruptIndex::Timer.as_u8());
    }
}

extern "x86-interrupt" fn keyboard_interrupt_handler(_stack_frame: InterruptStackFrame) {
    use pc_keyboard::{layouts, DecodedKey, HandleControl, Keyboard, ScancodeSet1};
    use x86_64::instructions::port::Port;

    lazy_static! {
        // MapLettersToUnicode: Ctrl+letter decodes as U+0001..U+001A, which
        // is how the editor sees Ctrl+S (U+0013) as its save shortcut.
        static ref KEYBOARD: Mutex<Keyboard<layouts::Us104Key, ScancodeSet1>> = Mutex::new(
            Keyboard::new(ScancodeSet1::new(), layouts::Us104Key, HandleControl::MapLettersToUnicode)
        );
    }

    let mut keyboard = KEYBOARD.lock();
    let mut port = Port::new(0x60);
    let scancode: u8 = unsafe { port.read() };

    if let Ok(Some(key_event)) = keyboard.add_byte(scancode) {
        if let Some(key) = keyboard.process_keyevent(key_event) {
            use crate::desktop::Arrow;
            use pc_keyboard::KeyCode;
            match key {
                DecodedKey::Unicode(character) => crate::desktop::handle_key(character),
                DecodedKey::RawKey(KeyCode::ArrowUp) => {
                    crate::desktop::handle_arrow_key(Arrow::Up)
                }
                DecodedKey::RawKey(KeyCode::ArrowDown) => {
                    crate::desktop::handle_arrow_key(Arrow::Down)
                }
                DecodedKey::RawKey(KeyCode::ArrowLeft) => {
                    crate::desktop::handle_arrow_key(Arrow::Left)
                }
                DecodedKey::RawKey(KeyCode::ArrowRight) => {
                    crate::desktop::handle_arrow_key(Arrow::Right)
                }
                DecodedKey::RawKey(_) => {}
            }
        }
    }

    unsafe {
        PICS.lock().notify_end_of_interrupt(InterruptIndex::Keyboard.as_u8());
    }
}

extern "x86-interrupt" fn mouse_interrupt_handler(_stack_frame: InterruptStackFrame) {
    use x86_64::instructions::port::Port;

    let mut port = Port::new(0x60);
    let byte: u8 = unsafe { port.read() };

    if let Some(event) = crate::mouse::add_byte(byte) {
        crate::desktop::handle_mouse(event);
    }

    unsafe {
        PICS.lock().notify_end_of_interrupt(InterruptIndex::Mouse.as_u8());
    }
}
