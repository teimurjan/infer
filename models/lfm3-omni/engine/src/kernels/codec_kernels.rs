// The bindings of the four kernels of the codec waveform: repeat_rows, spectrum, inverse_rfft and overlap_add.

// Our GPU connection, a kernel with its buffers, and our error type.
use engine_core::dispatch::{BoundKernel, Dispatch, Work};
use engine_core::error::EngineError;
use engine_core::gpu::Gpu;

// The shared workgroup size.
use super::WORKGROUP_SIZE;

// The WGSL sources, copied into the program when it compiles.
const REPEAT_ROWS: &str = include_str!("repeat_rows.wgsl");
const SPECTRUM: &str = include_str!("spectrum.wgsl");
const INVERSE_RFFT: &str = include_str!("inverse_rfft.wgsl");
const OVERLAP_ADD: &str = include_str!("overlap_add.wgsl");

// One dispatch of `count` invocations over `buffers`, with the sizes of `sizes` as binding 0.
fn bind_simple(gpu: &Gpu, label: &'static str, shader: &str, sizes: &[u32], buffers: &[&wgpu::Buffer], count: u32, work_values: u64) -> Result<BoundKernel, EngineError> {
    let sizes = gpu.uniform_buffer(label, sizes);
    let bound: Vec<&wgpu::Buffer> = std::iter::once(&*sizes).chain(buffers.iter().copied()).collect();
    let dispatch = Dispatch::new(gpu, label, shader, &bound, [count.div_ceil(WORKGROUP_SIZE), 1, 1], Work::f32_values(label, work_values))?;
    Ok(BoundKernel::new(vec![dispatch], vec![sizes]))
}

// Each row of `input` [rows / factor][width] repeated `factor` times into `output` [rows][width].
pub fn bind_repeat_rows(gpu: &Gpu, [rows, width, factor]: [u32; 3], input: &wgpu::Buffer, output: &wgpu::Buffer) -> Result<BoundKernel, EngineError> {
    bind_simple(gpu, "repeat_rows", REPEAT_ROWS, &[rows, width, factor], &[input, output], rows * width, 2 * u64::from(rows * width))
}

// The real and imaginary parts [rows][2][bins] from the log magnitudes and angles at the start of rows of `stride` values.
pub fn bind_spectrum(gpu: &Gpu, [rows, bins, stride]: [u32; 3], input: &wgpu::Buffer, output: &wgpu::Buffer) -> Result<BoundKernel, EngineError> {
    bind_simple(gpu, "spectrum", SPECTRUM, &[rows, bins, stride], &[input, output], rows * bins, 4 * u64::from(rows * bins))
}

// The buffers of the inverse real FFT.
pub struct InverseRfftBuffers<'a> {
    pub spectrum: &'a wgpu::Buffer,
    pub cos_table: &'a wgpu::Buffer,
    pub sin_table: &'a wgpu::Buffer,
    pub window: &'a wgpu::Buffer,
    pub frames: &'a wgpu::Buffer,
}

// The windowed frames [rows][size] of the spectra of `buffers.spectrum`.
pub fn bind_inverse_rfft(gpu: &Gpu, [rows, size]: [u32; 2], buffers: &InverseRfftBuffers) -> Result<BoundKernel, EngineError> {
    let bound = [buffers.spectrum, buffers.cos_table, buffers.sin_table, buffers.window, buffers.frames];
    // Each sample reads every bin of its row.
    bind_simple(gpu, "inverse_rfft", INVERSE_RFFT, &[rows, size], &bound, rows * size, u64::from(rows * size) * u64::from(size))
}

// The waveform [samples] of `frames` [frames][size] with a hop of `hop` samples, without `trim` samples at each end.
pub fn bind_overlap_add(gpu: &Gpu, [frames, size, hop, trim]: [u32; 4], buffers: [&wgpu::Buffer; 3]) -> Result<BoundKernel, EngineError> {
    let samples = (frames - 1) * hop + size - 2 * trim;
    bind_simple(gpu, "overlap_add", OVERLAP_ADD, &[frames, size, hop, trim, samples], &buffers, samples, 4 * u64::from(samples))
}
