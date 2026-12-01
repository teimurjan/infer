// The workgroup grid of the packed matrix-vector kernel, and when it applies.

// The sizes of a linear layer, and the bit width of packed weights.
use crate::layers::LinearShape;
use crate::weights::WeightBits;

// Output columns per workgroup. It must match COLUMNS in matvec_grouped.wgsl.
const COLUMNS: u32 = 4;
// Values of one group in the kernel: 16 bytes of 4-bit values.
const GROUP_VALUES: u32 = 32;

// True if matvec_grouped.wgsl can run this layer: one input row, 4-bit weights, and one scale per 32 values.
pub(super) fn fits_matvec(linear: &LinearShape, bits: WeightBits, groups: u32) -> bool {
    linear.rows == 1 && matches!(bits, WeightBits::Four) && groups > 0 && linear.in_features == groups * GROUP_VALUES
}

// The workgroups that cover every output column: one workgroup per 4 columns.
pub(super) fn matvec_workgroups(linear: &LinearShape) -> [u32; 3] {
    [linear.out_features.div_ceil(COLUMNS), 1, 1]
}
