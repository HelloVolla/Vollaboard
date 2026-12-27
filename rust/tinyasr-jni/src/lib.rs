//! JNI wrapper around tinyasr for Vollaboard (Kotlin side: `TinyAsrNative`).
//!
//! One handle = loaded models + one live session. The Kotlin side calls it from
//! one thread at a time and closes each handle exactly once.
//!
//! - push():      feed 16 kHz mono PCM
//! - committed(): final words since the last call ("" if none); they never change
//! - partial():   the words not final yet, or null when unchanged since the last call
//! - finish():    end the session: everything left becomes committed

use jni::JNIEnv;
use jni::objects::{JClass, JShortArray, JString};
use jni::sys::{jint, jlong, jstring};
use std::time::Instant;
use tinyasr::{Event, Models, Options, Session, Word};

struct Handle {
    // Declared before `models`, so it's dropped first: it borrows them.
    session: Session<'static>,
    lang: String,
    committed: String,
    partial: Option<String>,
    models: Box<Models>,
}

impl Handle {
    fn new_session(models: &Models, lang: &str) -> Session<'static> {
        // Safe: the models live in a Box owned by the same Handle, which drops the session first.
        let models: &'static Models = unsafe { &*(models as *const Models) };
        let start = Instant::now();
        let opt = Options {
            start_lang: lang.to_owned(),
            clock: Some(Box::new(move || start.elapsed().as_secs_f64())),
            ..Default::default()
        };
        Session::new(models, &[lang], opt)
    }

    fn apply(&mut self, events: Vec<Event>) {
        for e in events {
            match e {
                Event::Commit(words) => {
                    add_words(&mut self.committed, &words);
                    // The committed words are no longer partial.
                    self.partial = Some(String::new());
                }
                Event::Partial { open, tail } => {
                    let mut text = String::new();
                    add_words(&mut text, &open);
                    add_words(&mut text, &tail);
                    self.partial = Some(text);
                }
                // Replace comes only with the paragraph model, which we don't load.
                _ => {}
            }
        }
    }
}

/// Appends words to text: a space between them, except where a word joins the previous one.
fn add_words(text: &mut String, words: &[Word]) {
    for w in words {
        if !text.is_empty() && !w.join {
            text.push(' ');
        }
        text.push_str(&w.text);
    }
}

/// # Safety
/// `handle` came from nativeOpen and was not closed yet.
unsafe fn handle<'a>(handle: jlong) -> &'a mut Handle {
    unsafe { &mut *(handle as *mut Handle) }
}

fn to_jstring(env: &mut JNIEnv, s: &str) -> jstring {
    env.new_string(s).map(|s| s.into_raw()).unwrap_or(std::ptr::null_mut())
}

/// Loads the models and starts a session. Returns 0 on failure. Slow: call off the main thread.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_volla_vollaboard_recognition_recognizers_sources_TinyAsrNative_nativeOpen(
    mut env: JNIEnv,
    _class: JClass,
    asr: JString,
    vad: JString,
    lang: JString,
    threads: jint,
) -> jlong {
    let (Ok(asr), Ok(vad), Ok(lang)) = (env.get_string(&asr), env.get_string(&vad), env.get_string(&lang)) else {
        return 0;
    };
    let (asr, vad, lang): (String, String, String) = (asr.into(), vad.into(), lang.into());
    let mut models = match Models::load_file(&asr, &vad) {
        Ok(m) => Box::new(m),
        Err(_) => return 0,
    };
    models.set_threads(threads.max(1) as usize);
    let session = Handle::new_session(&models, &lang);
    let h = Handle { session, lang, committed: String::new(), partial: None, models };
    Box::into_raw(Box::new(h)) as jlong
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_volla_vollaboard_recognition_recognizers_sources_TinyAsrNative_nativePush(
    env: JNIEnv,
    _class: JClass,
    h: jlong,
    pcm: JShortArray,
    len: jint,
) {
    let h = unsafe { handle(h) };
    let mut buf = vec![0i16; len.max(0) as usize];
    if env.get_short_array_region(&pcm, 0, &mut buf).is_err() {
        return;
    }
    let samples: Vec<f32> = buf.iter().map(|&s| s as f32 / 32768.0).collect();
    let events = h.session.push(&samples);
    h.apply(events);
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_volla_vollaboard_recognition_recognizers_sources_TinyAsrNative_nativeCommitted(
    mut env: JNIEnv,
    _class: JClass,
    h: jlong,
) -> jstring {
    let h = unsafe { handle(h) };
    let text = std::mem::take(&mut h.committed);
    to_jstring(&mut env, &text)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_volla_vollaboard_recognition_recognizers_sources_TinyAsrNative_nativePartial(
    mut env: JNIEnv,
    _class: JClass,
    h: jlong,
) -> jstring {
    let h = unsafe { handle(h) };
    match h.partial.take() {
        Some(text) => to_jstring(&mut env, &text),
        None => std::ptr::null_mut(),
    }
}

/// Ends the session (all words become committed) and starts a fresh one on the same models.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_volla_vollaboard_recognition_recognizers_sources_TinyAsrNative_nativeFinish(
    _env: JNIEnv,
    _class: JClass,
    h: jlong,
) {
    let h = unsafe { handle(h) };
    let events = h.session.finish();
    h.apply(events);
    h.session = Handle::new_session(&h.models, &h.lang);
}

/// Drops everything heard so far and starts a fresh session.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_volla_vollaboard_recognition_recognizers_sources_TinyAsrNative_nativeReset(
    _env: JNIEnv,
    _class: JClass,
    h: jlong,
) {
    let h = unsafe { handle(h) };
    h.session = Handle::new_session(&h.models, &h.lang);
    h.committed.clear();
    h.partial = None;
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_volla_vollaboard_recognition_recognizers_sources_TinyAsrNative_nativeClose(
    _env: JNIEnv,
    _class: JClass,
    h: jlong,
) {
    if h != 0 {
        drop(unsafe { Box::from_raw(h as *mut Handle) });
    }
}
