//! Desktop check: transcribes 16 kHz mono 16-bit WAV files with a tinyasr model,
//! the same way the app does (streaming session, then finish).
//!
//! cargo run --release --example wav -- MODEL.tzf silero_vad.onnx LANG file.wav [file.wav ...]

use std::time::Instant;
use tinyasr::{Event, Models, Options, Session, Word};

fn read_wav(path: &str) -> Vec<f32> {
    let data = std::fs::read(path).expect("read wav");
    let mut pos = 12;
    while pos + 8 <= data.len() {
        let id = &data[pos..pos + 4];
        let size = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap()) as usize;
        if id == b"data" {
            return data[pos + 8..pos + 8 + size]
                .chunks_exact(2)
                .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
                .collect();
        }
        pos += 8 + size + (size & 1);
    }
    panic!("{path}: no data chunk");
}

fn add_words(text: &mut String, words: &[Word]) {
    for w in words {
        if !text.is_empty() && !w.join {
            text.push(' ');
        }
        text.push_str(&w.text);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (asr, vad, lang) = (&args[1], &args[2], &args[3]);
    let mut models = Models::load_file(asr, vad).expect("load models");
    models.set_threads(4);

    for wav in &args[4..] {
        let audio = read_wav(wav);
        let started = Instant::now();
        let mut session = Session::new(&models, &[lang.as_str()], Options::default());
        let mut text = String::new();
        // 0.2 s blocks, like the app's microphone loop.
        let mut events = Vec::new();
        for block in audio.chunks(3200) {
            events.extend(session.push(block));
        }
        events.extend(session.finish());
        for e in events {
            if let Event::Commit(words) = e {
                add_words(&mut text, &words);
            }
        }
        let secs = audio.len() as f64 / 16000.0;
        println!("{wav} ({secs:.1}s audio, {:.2}s work)\n  {text}", started.elapsed().as_secs_f64());
    }
}
