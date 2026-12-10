mod assets;
mod chat;
mod encoding;
mod engine;
mod storage;
mod tools;
mod ui;
mod worker;

pub fn run() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_inner_size([1150.0, 780.0])
            .with_min_inner_size([720.0, 480.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Qwen4 Local Studio",
        options,
        Box::new(|cc| Ok(Box::new(ui::Desktop::new(&cc.egui_ctx)))),
    )
}
