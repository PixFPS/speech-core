//! What CUDA does only once in a process, at the first run of any model, takes nearly as long as
//! opening a big one: it starts on the card and gets its routines there. A tiny model with the same
//! kinds of steps can do that while the big one is still being read.
use super::{GpuBackend, Needs, Session};
use anyhow::Result;
use ort::value::TensorRef;

/// Returns when it is done. Nothing depends on it, so a failure is only noted: the big model then
/// meets the same one and says so.
pub(crate) fn warm_up_cuda() {
    if super::cuda_has_started() {
        return;
    }
    if let Err(e) = run(GpuBackend::Cuda) {
        tracing::debug!("CUDA did not warm up: {e:#}");
    }
}

fn run(backend: GpuBackend) -> Result<usize> {
    let mut session = Session::builder(1, backend, Needs::Any)?.commit_from_memory(&model())?;
    let sound = ndarray::Array4::<f32>::zeros((1, 1, WIDTH, WIDTH));
    let found = session.run(ort::inputs![TensorRef::from_array_view(&sound)?])?;
    Ok(found[0].try_extract_tensor::<f32>()?.1.len())
}

/// The input is this long both ways, and so are the lists of numbers in the model.
const WIDTH: usize = 64;

/// Types of numbers, as ONNX counts them.
const F32: u64 = 1;
const F16: u64 = 10;

/// The steps of a Parakeet encoder, once each: it makes the sound shorter, compares every moment
/// with every other one, and looks at its neighbours.
fn model() -> Vec<u8> {
    let w = WIDTH as u64;
    let ints = |name: &str, values: &[u64]| [text(1, name), values.iter().flat_map(|&v| number(8, v)).collect(), number(20, 7)].concat();
    let int = |name: &str, value: u64| [text(1, name), number(3, value), number(20, 2)].concat();
    let step = |kind: &str, from: &[&str], to: &str, how: &[Vec<u8>]| {
        let mut node: Vec<u8> = from.iter().flat_map(|name| text(1, name)).collect();
        node.extend([text(2, to), text(4, kind)].concat());
        node.extend(how.iter().flat_map(|a| part(5, a)));
        part(1, &node)
    };
    // All zeros. Only the shapes matter.
    let weights = |name: &str, shape: &[u64]| {
        let size = shape.iter().product::<u64>() as usize * 2;
        part(5, &[shape.iter().flat_map(|&n| number(1, n)).collect(), number(2, F16), text(8, name), part(9, &vec![0; size])].concat())
    };
    let tensor = |field: u64, name: &str, shape: &[u64]| {
        let shape: Vec<u8> = shape.iter().flat_map(|&n| part(1, &number(1, n))).collect();
        let kind = part(1, &[number(1, F32), part(2, &shape)].concat());
        part(field, &[text(1, name), part(2, &kind)].concat())
    };
    let graph = [
        step("Cast", &["sound"], "half", &[int("to", F16)]),
        step("Conv", &["half", "w1", "b"], "a", &[ints("strides", &[2, 2]), ints("pads", &[1, 1, 1, 1])]),
        step("Relu", &["a"], "a1", &[]),
        step("Conv", &["a1", "w2", "b"], "c", &[int("group", w), ints("strides", &[2, 2]), ints("pads", &[1, 1, 1, 1])]),
        step("Conv", &["c", "w3", "b"], "c1", &[]),
        // (1, 64, 16, 16) to (1, 16, 16, 64)
        step("Transpose", &["c1"], "t", &[ints("perm", &[0, 2, 3, 1])]),
        step("LayerNormalization", &["t", "b", "b"], "n", &[]),
        step("MatMul", &["n", "m"], "q", &[]),
        step("Add", &["q", "b"], "q1", &[]),
        step("Transpose", &["q1"], "k", &[ints("perm", &[0, 1, 3, 2])]),
        step("MatMul", &["q1", "k"], "s", &[]),
        step("Softmax", &["s"], "p", &[]),
        step("MatMul", &["p", "q1"], "v", &[]),
        step("ReduceMean", &["v"], "z", &[ints("axes", &[1]), int("keepdims", 0)]),
        step("Transpose", &["z"], "z1", &[ints("perm", &[0, 2, 1])]),
        step("Conv", &["z1", "w4", "b"], "d", &[int("group", w), ints("pads", &[4, 4])]),
        step("Conv", &["d", "w5", "b"], "e", &[]),
        step("Sigmoid", &["e"], "g", &[]),
        step("Mul", &["e", "g"], "h", &[]),
        step("Cast", &["h"], "found", &[int("to", F32)]),
        text(2, "warm up"),
        weights("w1", &[w, 1, 3, 3]),
        weights("w2", &[w, 1, 3, 3]),
        weights("w3", &[w, w, 1, 1]),
        weights("w4", &[w, 1, 9]),
        weights("w5", &[w, w, 1]),
        weights("m", &[w, w]),
        weights("b", &[w]),
        tensor(11, "sound", &[1, 1, w, w]),
        tensor(12, "found", &[1, w, w / 4]),
    ];
    [number(1, 8), part(7, &graph.concat()), part(8, &number(2, 17))].concat()
}

/// A whole number, as protobuf writes it.
fn varint(mut value: u64) -> Vec<u8> {
    let mut out = Vec::new();
    while value > 127 {
        out.push(value as u8 | 128);
        value >>= 7;
    }
    out.push(value as u8);
    out
}

fn number(field: u64, value: u64) -> Vec<u8> {
    [varint(field << 3), varint(value)].concat()
}

fn part(field: u64, bytes: &[u8]) -> Vec<u8> {
    [&varint(field << 3 | 2)[..], &varint(bytes.len() as u64), bytes].concat()
}

fn text(field: u64, text: &str) -> Vec<u8> {
    part(field, text.as_bytes())
}

/// Any model that is open.
#[cfg(test)]
pub(crate) fn tiny() -> Result<Session> {
    let folder = tempfile::tempdir()?;
    let path = folder.path().join("tiny.onnx");
    std::fs::write(&path, model())?;
    Session::new(&path, 1, false)
}

#[test]
fn the_tiny_model_works() {
    assert_eq!(run(GpuBackend::Cpu).unwrap(), WIDTH * WIDTH / 4);
}
