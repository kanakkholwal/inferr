use anyhow::{Context, Result};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::errors::Error;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::probe::Hint;

/// Whisper's input sample rate.
pub const RATE: u32 = 16_000;

/// Decodes any supported container/codec to mono f32 at [`RATE`].
pub fn load_16k_mono(path: &str) -> Result<Vec<f32>> {
    let file = std::fs::File::open(path).with_context(|| format!("opening {path}"))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = std::path::Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
    {
        hint.with_extension(ext);
    }
    let probed = symphonia::default::get_probe().format(
        &hint,
        mss,
        &Default::default(),
        &Default::default(),
    )?;
    let mut format = probed.format;
    let track = format.default_track().context("no audio track")?;
    let track_id = track.id;
    let mut dec =
        symphonia::default::get_codecs().make(&track.codec_params, &Default::default())?;
    let (mut mono, mut rate) = (Vec::new(), RATE);
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(Error::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e.into()),
        };
        if packet.track_id() != track_id {
            continue;
        }
        let buf = match dec.decode(&packet) {
            Ok(b) => b,
            Err(Error::DecodeError(_)) => continue,
            Err(e) => return Err(e.into()),
        };
        let spec = *buf.spec();
        rate = spec.rate;
        let ch = spec.channels.count();
        let mut sb = SampleBuffer::<f32>::new(buf.capacity() as u64, spec);
        sb.copy_interleaved_ref(buf);
        mono.extend(
            sb.samples()
                .chunks(ch)
                .map(|f| f.iter().sum::<f32>() / ch as f32),
        );
    }
    Ok(resample(&mono, rate, RATE))
}

/// Box-filter then linear interpolation. Crude next to a sinc resampler, but speech
/// recognition is insensitive to the small aliasing it leaves.
fn resample(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || x.is_empty() {
        return x.to_vec();
    }
    let ratio = from as f64 / to as f64;
    let w = (ratio.floor() as usize).max(1);
    let smoothed: Vec<f32> = if w > 1 {
        let mut acc = 0f32;
        let mut out = Vec::with_capacity(x.len());
        for i in 0..x.len() {
            acc += x[i];
            if i >= w {
                acc -= x[i - w];
            }
            out.push(acc / w.min(i + 1) as f32);
        }
        out
    } else {
        x.to_vec()
    };
    let n = (x.len() as f64 / ratio) as usize;
    (0..n)
        .map(|i| {
            let p = i as f64 * ratio;
            let (j, f) = (p as usize, (p.fract()) as f32);
            let a = smoothed[j.min(x.len() - 1)];
            let b = smoothed[(j + 1).min(x.len() - 1)];
            a + (b - a) * f
        })
        .collect()
}
