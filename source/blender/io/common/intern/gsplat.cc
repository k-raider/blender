/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "IO_gsplat.hh"

#include <cmath>
#include <numbers>
#include <string>

#include "BLI_array.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_quaternion.hh"
#include "BLI_math_solvers.hh"

#include "BKE_pointcloud.hh"

#include "DNA_pointcloud_types.h"

namespace blender::io::gsplat {

std::string sh_attribute_name(const int index)
{
  return "radiance:sh_" + std::to_string(index);
}

/* -------------------------------------------------------------------- */
/** \name Attribute Accessors
 * \{ */

GsplatMutableAttributeAccessor::GsplatMutableAttributeAccessor(PointCloud &point_cloud,
                                                               const int sh_degrees)
    : point_cloud_(point_cloud), attributes_(point_cloud.attributes_for_write())
{
  radiance_base_attr_ = attributes_.ensure_for_write_span<float4>(ATTR_RADIANCE_BASE,
                                                                  bke::AttrDomain::Point);
  scales_attr_ = attributes_.ensure_for_write_span<float3>(ATTR_SCALE, bke::AttrDomain::Point);
  rotations_attr_ = attributes_.ensure_for_write_span<math::Quaternion>(ATTR_ROTATION,
                                                                        bke::AttrDomain::Point);

  for (int degree = 1; degree <= sh_degrees; ++degree) {
    const int num_harmonics = (2 * degree + 1);
    for (int harmonic = 0; harmonic < num_harmonics; ++harmonic) {
      sh_attrs_.append_as(attributes_.ensure_for_write_span<float3>(
          sh_attribute_name(sh_attrs_.size()), bke::AttrDomain::Point));
      sh_spans_for_write_.append(sh_attrs_[sh_attrs_.size() - 1].span);
    }
  }
}

MutableSpan<float3> GsplatMutableAttributeAccessor::positions_for_write()
{
  return point_cloud_.positions_for_write();
}

MutableSpan<float4> GsplatMutableAttributeAccessor::radiance_base_for_write()
{
  return radiance_base_attr_.span;
}

MutableSpan<float3> GsplatMutableAttributeAccessor::scales_for_write()
{
  return scales_attr_.span;
}

MutableSpan<math::Quaternion> GsplatMutableAttributeAccessor::rotations_for_write()
{
  return rotations_attr_.span;
}

Span<MutableSpan<float3>> GsplatMutableAttributeAccessor::sh_for_write()
{
  return sh_spans_for_write_;
}

void GsplatMutableAttributeAccessor::finish()
{
  radiance_base_attr_.finish();
  scales_attr_.finish();
  rotations_attr_.finish();
  for (bke::SpanAttributeWriter<float3> &sh_attr : sh_attrs_) {
    sh_attr.finish();
  }
}

/* Highest degree for which all SH attributes of that and lower degrees exist. */
static int find_sh_degree(const bke::AttributeAccessor &attributes)
{
  int degree = 0;
  for (int next_degree = 1; next_degree <= MAX_SH_DEGREE; next_degree++) {
    for (int i = dimension_for_degree(degree); i < dimension_for_degree(next_degree); i++) {
      const std::optional<bke::AttributeMetaData> meta_data = attributes.lookup_meta_data(
          sh_attribute_name(i));
      if (!meta_data || meta_data->domain != bke::AttrDomain::Point) {
        return degree;
      }
    }
    degree = next_degree;
  }
  return degree;
}

/* Keep in sync with the defaults in `draw_cache_impl_gsplat.cc`, so that exported files look like
 * the viewport even when some attributes are missing. */
constexpr float default_scale = 1e-2f;
constexpr float default_opacity = 0.5f;

GsplatAttributeReader::GsplatAttributeReader(const PointCloud &point_cloud)
{
  const bke::AttributeAccessor attributes = point_cloud.attributes();
  positions_ = point_cloud.positions();
  radiance_base_ = VArraySpan<float4>(*attributes.lookup_or_default<float4>(
      ATTR_RADIANCE_BASE, bke::AttrDomain::Point, float4(0.0f, 0.0f, 0.0f, default_opacity)));
  scales_ = VArraySpan<float3>(*attributes.lookup_or_default<float3>(
      ATTR_SCALE, bke::AttrDomain::Point, float3(default_scale)));
  rotations_ = VArraySpan<math::Quaternion>(*attributes.lookup_or_default<math::Quaternion>(
      ATTR_ROTATION, bke::AttrDomain::Point, math::Quaternion::identity()));

  sh_degree_ = find_sh_degree(attributes);
  for (int i = 0; i < dimension_for_degree(sh_degree_); i++) {
    sh_attrs_.append(VArraySpan<float3>(*attributes.lookup_or_default<float3>(
        sh_attribute_name(i), bke::AttrDomain::Point, float3(0.0f))));
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Spherical Harmonics
 * \{ */

void eval_sh_basis(const int degree, const float3 &dir, MutableSpan<float> r_basis)
{
  BLI_assert(degree >= 0 && degree <= MAX_SH_DEGREE);
  BLI_assert(r_basis.size() == dimension_for_degree(degree));
  if (degree < 1) {
    return;
  }

  /* Constants and formulas follow the reference 3DGS implementation (`sh_utils.py`), extended to
   * degree 4 like gsplat / SPZ. The formulas assume a unit-length direction. */
  const float x = dir.x, y = dir.y, z = dir.z;

  constexpr float C1 = 0.4886025119029199f;
  r_basis[0] = -C1 * y;
  r_basis[1] = C1 * z;
  r_basis[2] = -C1 * x;
  if (degree < 2) {
    return;
  }

  const float xx = x * x, yy = y * y, zz = z * z;
  const float xy = x * y, yz = y * z, xz = x * z;
  constexpr float C2[5] = {1.0925484305920792f,
                           -1.0925484305920792f,
                           0.31539156525252005f,
                           -1.0925484305920792f,
                           0.5462742152960396f};
  r_basis[3] = C2[0] * xy;
  r_basis[4] = C2[1] * yz;
  r_basis[5] = C2[2] * (2.0f * zz - xx - yy);
  r_basis[6] = C2[3] * xz;
  r_basis[7] = C2[4] * (xx - yy);
  if (degree < 3) {
    return;
  }

  constexpr float C3[7] = {-0.5900435899266435f,
                           2.890611442640554f,
                           -0.4570457994644658f,
                           0.3731763325901154f,
                           -0.4570457994644658f,
                           1.445305721320277f,
                           -0.5900435899266435f};
  r_basis[8] = C3[0] * y * (3.0f * xx - yy);
  r_basis[9] = C3[1] * xy * z;
  r_basis[10] = C3[2] * y * (4.0f * zz - xx - yy);
  r_basis[11] = C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy);
  r_basis[12] = C3[4] * x * (4.0f * zz - xx - yy);
  r_basis[13] = C3[5] * z * (xx - yy);
  r_basis[14] = C3[6] * x * (xx - 3.0f * yy);
  if (degree < 4) {
    return;
  }

  constexpr float C4[9] = {2.5033429417967046f,
                           -1.7701307697799304f,
                           0.9461746957575601f,
                           -0.6690465435572892f,
                           0.10578554691520431f,
                           -0.6690465435572892f,
                           0.47308734787878004f,
                           -1.7701307697799304f,
                           0.6258357354491761f};
  r_basis[15] = C4[0] * xy * (xx - yy);
  r_basis[16] = C4[1] * yz * (3.0f * xx - yy);
  r_basis[17] = C4[2] * xy * (7.0f * zz - 1.0f);
  r_basis[18] = C4[3] * yz * (7.0f * zz - 3.0f);
  r_basis[19] = C4[4] * (zz * (35.0f * zz - 30.0f) + 3.0f);
  r_basis[20] = C4[5] * xz * (7.0f * zz - 3.0f);
  r_basis[21] = C4[6] * (xx - yy) * (7.0f * zz - 1.0f);
  r_basis[22] = C4[7] * xz * (xx - 3.0f * yy);
  r_basis[23] = C4[8] * (xx * (xx - 3.0f * yy) - yy * (3.0f * xx - yy));
}

/* Solve `lhs * X = rhs` for X in place of rhs, with lhs an n x n and rhs an n x m row-major
 * matrix, using Gaussian elimination with partial pivoting. */
static void solve_linear_system(const int n, const int m, Vector<double> &lhs, Vector<double> &rhs)
{
  for (int col = 0; col < n; col++) {
    int pivot = col;
    for (int row = col + 1; row < n; row++) {
      if (std::abs(lhs[row * n + col]) > std::abs(lhs[pivot * n + col])) {
        pivot = row;
      }
    }
    if (pivot != col) {
      for (int k = 0; k < n; k++) {
        std::swap(lhs[col * n + k], lhs[pivot * n + k]);
      }
      for (int k = 0; k < m; k++) {
        std::swap(rhs[col * m + k], rhs[pivot * m + k]);
      }
    }
    const double inv_pivot = 1.0 / lhs[col * n + col];
    for (int row = 0; row < n; row++) {
      if (row == col) {
        continue;
      }
      const double factor = lhs[row * n + col] * inv_pivot;
      if (factor == 0.0) {
        continue;
      }
      for (int k = col; k < n; k++) {
        lhs[row * n + k] -= factor * lhs[col * n + k];
      }
      for (int k = 0; k < m; k++) {
        rhs[row * m + k] -= factor * rhs[col * m + k];
      }
    }
  }
  for (int row = 0; row < n; row++) {
    const double inv_diagonal = 1.0 / lhs[row * n + row];
    for (int k = 0; k < m; k++) {
      rhs[row * m + k] *= inv_diagonal;
    }
  }
}

/**
 * Compute the matrices that map SH coefficients of the function `f` to coefficients of
 * `g(w) = f(O^T * w)`, for each band 1..degree, with O orthogonal (possibly a reflection).
 *
 * Every band spans a rotation invariant function space, so the mapping is linear within each
 * band. It is found by least squares fit on a fixed set of well distributed directions:
 * `A * D = B` with `A[k][j] = Y_j(w_k)` and `B[k][j] = Y_j(O^T * w_k)`. Doing it numerically keeps
 * it independent of the sign conventions of the basis, as long as #eval_sh_basis is used
 * consistently.
 */
static Vector<Vector<float>> compute_sh_band_matrices(const float3x3 &orthogonal, const int degree)
{
  Vector<Vector<float>> result;
  if (degree < 1) {
    return result;
  }

  /* Spherical Fibonacci directions. Far more than the 9 functions of the largest band, so the
   * normal equations are well conditioned. */
  constexpr int num_directions = 64;
  const float3x3 inverse = math::transpose(orthogonal);
  const int dimension = dimension_for_degree(degree);
  Vector<float> basis_a(num_directions * dimension);
  Vector<float> basis_b(num_directions * dimension);
  const double golden_angle = std::numbers::pi * (3.0 - std::sqrt(5.0));
  for (int k = 0; k < num_directions; k++) {
    const double z = 1.0 - (2.0 * k + 1.0) / num_directions;
    const double radius = std::sqrt(1.0 - z * z);
    const double phi = golden_angle * k;
    const float3 dir = float3(
        float(radius * std::cos(phi)), float(radius * std::sin(phi)), float(z));
    eval_sh_basis(degree, dir, basis_a.as_mutable_span().slice(k * dimension, dimension));
    eval_sh_basis(degree,
                  math::normalize(inverse * dir),
                  basis_b.as_mutable_span().slice(k * dimension, dimension));
  }

  for (int band = 1; band <= degree; band++) {
    const int n = 2 * band + 1;
    const int offset = band * band - 1;
    /* Normal equations: (A^T A) D = A^T B. */
    Vector<double> ata(n * n, 0.0);
    Vector<double> atb(n * n, 0.0);
    for (int k = 0; k < num_directions; k++) {
      const float *row_a = &basis_a[k * dimension + offset];
      const float *row_b = &basis_b[k * dimension + offset];
      for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
          ata[i * n + j] += double(row_a[i]) * row_a[j];
          atb[i * n + j] += double(row_a[i]) * row_b[j];
        }
      }
    }
    solve_linear_system(n, n, ata, atb);
    Vector<float> band_matrix(n * n);
    for (int i = 0; i < n * n; i++) {
      band_matrix[i] = float(atb[i]);
    }
    result.append(std::move(band_matrix));
  }
  return result;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Transform
 * \{ */

static bool is_identity_matrix(const float4x4 &matrix)
{
  constexpr float eps = 1e-6f;
  for (int col = 0; col < 4; col++) {
    for (int row = 0; row < 4; row++) {
      if (std::abs(matrix[col][row] - (col == row ? 1.0f : 0.0f)) > eps) {
        return false;
      }
    }
  }
  return true;
}

/* Orthogonal factor of the polar decomposition, computed from the SVD `M = U S V^T` as `U V^T`.
 * Robust for degenerate matrices. */
static float3x3 orthogonal_factor(const float3x3 &matrix)
{
  float3x3 u, v;
  float3 s;
  BLI_svd_m3(matrix.ptr(), u.ptr(), s, v.ptr());
  return u * math::transpose(v);
}

GsplatTransform::GsplatTransform(const float4x4 &matrix, const int sh_degree)
    : matrix_(matrix), linear_(matrix), sh_degree_(math::clamp(sh_degree, 0, MAX_SH_DEGREE))
{
  is_identity_ = is_identity_matrix(matrix);
  if (is_identity_) {
    is_similarity_ = true;
    return;
  }

  /* Detect rotation (with or without mirroring) combined with a uniform scale. The tolerance is
   * relative, so that it works for any scene scale. */
  const float3 lengths = float3(math::length(linear_.x_axis()),
                                math::length(linear_.y_axis()),
                                math::length(linear_.z_axis()));
  const float mean_length = (lengths.x + lengths.y + lengths.z) / 3.0f;
  constexpr float eps = 1e-5f;
  if (mean_length > 0.0f) {
    const float3x3 normalized = linear_ * (1.0f / mean_length);
    const bool uniform = math::abs(lengths.x - mean_length) < eps * mean_length &&
                         math::abs(lengths.y - mean_length) < eps * mean_length &&
                         math::abs(lengths.z - mean_length) < eps * mean_length;
    const bool orthogonal =
        math::abs(math::dot(normalized.x_axis(), normalized.y_axis())) < eps &&
        math::abs(math::dot(normalized.y_axis(), normalized.z_axis())) < eps &&
        math::abs(math::dot(normalized.z_axis(), normalized.x_axis())) < eps;
    if (uniform && orthogonal) {
      is_similarity_ = true;
      similarity_scale_ = mean_length;
      /* A gaussian is symmetric under point reflection, so a mirroring transform can be applied
       * to the shape as the proper rotation `-U`. */
      const float3x3 rotation = math::determinant(normalized) < 0.0f ? -normalized : normalized;
      similarity_rotation_ = math::normalize(math::to_quaternion(math::normalize(rotation)));
    }
  }

  /* SH are not symmetric under reflection (odd bands flip sign), so they use the true orthogonal
   * factor, including any mirroring. */
  const float3x3 sh_orthogonal = is_similarity_ ? linear_ * (1.0f / similarity_scale_) :
                                                  orthogonal_factor(linear_);
  sh_band_matrices_ = compute_sh_band_matrices(sh_orthogonal, sh_degree_);
}

float3 GsplatTransform::transform_position(const float3 &position) const
{
  if (is_identity_) {
    return position;
  }
  return math::transform_point(matrix_, position);
}

void GsplatTransform::transform_shape(float3 &scale, math::Quaternion &rotation) const
{
  if (is_identity_) {
    return;
  }
  if (is_similarity_) {
    rotation = math::normalize(similarity_rotation_ * rotation);
    scale *= similarity_scale_;
    return;
  }

  /* General case: Sigma' = M * Sigma * M^T with Sigma = R * S^2 * R^T. Written as A * A^T with
   * A = M * R * S, then decomposed again into a rotation and scales. */
  float3x3 a = linear_ * math::from_rotation<float3x3>(math::normalize(rotation));
  a.x_axis() *= scale.x;
  a.y_axis() *= scale.y;
  a.z_axis() *= scale.z;
  const float3x3 covariance = a * math::transpose(a);

  float3 eigen_values;
  float3x3 eigen_vectors;
  if (!BLI_eigen_solve_selfadjoint_m3(covariance.ptr(), eigen_values, eigen_vectors.ptr())) {
    /* Keep the splat visible rather than dropping it: approximate by the transformed axes. */
    scale = float3(math::length(a.x_axis()), math::length(a.y_axis()), math::length(a.z_axis()));
    return;
  }
  if (math::determinant(eigen_vectors) < 0.0f) {
    eigen_vectors.z_axis() = -eigen_vectors.z_axis();
  }
  scale = math::sqrt(math::max(eigen_values, float3(0.0f)));
  rotation = math::normalize(math::to_quaternion(math::normalize(eigen_vectors)));
}

void GsplatTransform::transform_sh(MutableSpan<float3> coefficients) const
{
  if (is_identity_) {
    return;
  }
  BLI_assert(coefficients.size() >= dimension_for_degree(sh_degree_));
  float3 band_input[2 * MAX_SH_DEGREE + 1];
  for (int band = 1; band <= sh_degree_; band++) {
    const int n = 2 * band + 1;
    const int offset = band * band - 1;
    const Span<float> band_matrix = sh_band_matrices_[band - 1];
    for (int j = 0; j < n; j++) {
      band_input[j] = coefficients[offset + j];
    }
    for (int i = 0; i < n; i++) {
      float3 sum(0.0f);
      for (int j = 0; j < n; j++) {
        sum += band_matrix[i * n + j] * band_input[j];
      }
      coefficients[offset + i] = sum;
    }
  }
}

void transform_point_cloud(PointCloud &point_cloud, const float4x4 &matrix)
{
  const int sh_degree = find_sh_degree(point_cloud.attributes());
  const GsplatTransform transform(matrix, sh_degree);
  if (transform.is_identity()) {
    return;
  }

  GsplatMutableAttributeAccessor accessor(point_cloud, sh_degree);
  MutableSpan<float3> positions = accessor.positions_for_write();
  MutableSpan<float3> scales = accessor.scales_for_write();
  MutableSpan<math::Quaternion> rotations = accessor.rotations_for_write();
  const Span<MutableSpan<float3>> sh_attrs = accessor.sh_for_write();
  Array<float3> sh(sh_attrs.size());

  for (const int i : positions.index_range()) {
    positions[i] = transform.transform_position(positions[i]);
    transform.transform_shape(scales[i], rotations[i]);
    if (!sh.is_empty()) {
      get_spherical_harmonics(sh_attrs, i, sh);
      transform.transform_sh(sh);
      set_spherical_harmonics(sh_attrs, i, sh);
    }
  }

  accessor.finish();
  point_cloud.tag_positions_changed();
}

/** \} */

}  // namespace blender::io::gsplat
