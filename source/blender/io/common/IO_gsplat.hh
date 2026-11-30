/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include <string>

#include "BLI_assert.hh"
#include "BLI_math_base.hh"
#include "BLI_math_matrix_types.hh"
#include "BLI_math_rotation.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_span.hh"
#include "BLI_vector.hh"
#include "BLI_virtual_array.hh"

#include "BKE_attribute.hh"

namespace blender {

struct PointCloud;

namespace io::gsplat {

/* Maximum spherical harmonics degree supported by the IO helpers (matches SPZ's SH_MAX_DEGREE). */
constexpr int MAX_SH_DEGREE = 4;

/* Names of the point cloud attributes used to store gaussian splats. */
inline constexpr const char *ATTR_RADIANCE_BASE = "radiance:base";
inline constexpr const char *ATTR_SCALE = "scale";
inline constexpr const char *ATTR_ROTATION = "rotation";
std::string sh_attribute_name(int index);

class GsplatMutableAttributeAccessor {
  PointCloud &point_cloud_;
  bke::MutableAttributeAccessor attributes_;

  bke::SpanAttributeWriter<float3> scales_attr_;
  bke::SpanAttributeWriter<float4> radiance_base_attr_;
  bke::SpanAttributeWriter<math::Quaternion> rotations_attr_;
  Vector<bke::SpanAttributeWriter<float3>> sh_attrs_;
  Vector<MutableSpan<float3>> sh_spans_for_write_;

 public:
  GsplatMutableAttributeAccessor(PointCloud &point_cloud, int sh_degrees);

  MutableSpan<float3> positions_for_write();
  MutableSpan<float4> radiance_base_for_write();
  MutableSpan<float3> scales_for_write();
  MutableSpan<math::Quaternion> rotations_for_write();
  Span<MutableSpan<float3>> sh_for_write();

  void finish();
};

/* Read-only counterpart of #GsplatMutableAttributeAccessor.
 *
 * Missing attributes fall back to the same defaults the viewport uses: identity rotation, unit
 * scale, zero radiance and full opacity. The SH degree is the highest degree for which all
 * `radiance:sh_<i>` attributes exist. */
class GsplatAttributeReader {
  Span<float3> positions_;
  VArraySpan<float4> radiance_base_;
  VArraySpan<float3> scales_;
  VArraySpan<math::Quaternion> rotations_;
  Vector<VArraySpan<float3>> sh_attrs_;
  int sh_degree_ = 0;

 public:
  explicit GsplatAttributeReader(const PointCloud &point_cloud);

  int size() const
  {
    return int(positions_.size());
  }
  int sh_degree() const
  {
    return sh_degree_;
  }
  Span<float3> positions() const
  {
    return positions_;
  }
  /* RGB holds the raw DC SH coefficients (f_dc), alpha holds the activated opacity. */
  Span<float4> radiance_base() const
  {
    return radiance_base_;
  }
  /* Activated scales (standard deviations along the local axes). */
  Span<float3> scales() const
  {
    return scales_;
  }
  Span<math::Quaternion> rotations() const
  {
    return rotations_;
  }
  /* Coefficients of degree 1 and above, `dimension_for_degree(sh_degree())` of them. */
  Span<VArraySpan<float3>> sh() const
  {
    return sh_attrs_;
  }
};

inline int degree_for_dimension(const int dimension)
{
  if (dimension < 3) {
    return 0;
  }
  if (dimension < 8) {
    return 1;
  }
  if (dimension < 15) {
    return 2;
  }
  if (dimension < 24) {
    return 3;
  }
  return 4;
}

inline int dimension_for_degree(const int degree)
{
  switch (degree) {
    case 0:
      return 0;
    case 1:
      return 3;
    case 2:
      return 8;
    case 3:
      return 15;
    case 4:
      return 24;
    default:
      return 0;
  }
}

/* Get spherical harmonics for given point.
 * Essentially a slice of all elements of the sh_attrs at the given index.
 *
 * The sh_attrs are used read-only. The reason it is a MutableSpan is for the ease of integration
 * with the IO code that acquires attributes for write. */
inline void get_spherical_harmonics(const Span<MutableSpan<float3>> sh_attrs,
                                    const int point_index,
                                    const MutableSpan<float3> spherical_harmonics)
{
  BLI_assert(spherical_harmonics.size() == sh_attrs.size());
  for (const int64_t i : sh_attrs.index_range()) {
    spherical_harmonics[i] = sh_attrs[i][point_index];
  }
}

/* Set spherical harmonics attributes for the given point. */
inline void set_spherical_harmonics(const Span<MutableSpan<float3>> sh_attrs,
                                    const int point_index,
                                    const Span<float3> spherical_harmonics)
{
  BLI_assert(spherical_harmonics.size() == sh_attrs.size());
  for (const int k : sh_attrs.index_range()) {
    sh_attrs[k][point_index] = spherical_harmonics[k];
  }
}

/* Files that are saved using the original Gaussian Splatting paper are encoding opacity and scale
 * in a special way: they save values before an activation functions are applied for fitting. These
 * activation function needs to be applied in order to get an actually usable scale of the gaussian
 * and its opacity.
 *
 * This class encapsulates implementation of these functions. Formulas are from supplemental code
 * of the paper "Gaussian Point Splatting" (2026) by Joris Rijsdijk et al.
 * See gaussian_loader.cu, recordToCPUGaussian(). */
struct OriginalActivationFunctions {
  static float decode_opacity(const float opacity)
  {
    return math::clamp(1.0f / (1.0f + math::exp(-opacity)), 0.0f, 1.0f);
  }
  static float3 decode_scale(const float3 scale)
  {
    return math::exp(scale);
  }

  /* Inverse of #decode_opacity (logit). The input is clamped away from 0 and 1 to keep the result
   * finite. */
  static float encode_opacity(const float opacity)
  {
    const float clamped = math::clamp(opacity, 1e-6f, 1.0f - 1e-6f);
    return math::log(clamped / (1.0f - clamped));
  }
  /* Inverse of #decode_scale. Zero and negative scales are clamped to a tiny positive value. */
  static float3 encode_scale(const float3 scale)
  {
    return math::log(math::max(scale, float3(1e-12f)));
  }
};

/* Normalization constant of the degree 0 SH basis function. A DC coefficient c maps to the color
 * `c * SH_C0 + 0.5`. */
constexpr float SH_C0 = 0.28209479177387814f;

/**
 * Evaluate the real SH basis functions of degree 1 to \a degree for the unit direction \a dir,
 * using the conventions (ordering and signs) of the reference 3DGS implementation, i.e. the order
 * in which coefficients are stored in `radiance:sh_<i>` and `f_rest_<i>`.
 *
 * \a r_basis must have `dimension_for_degree(degree)` elements. The DC term (#SH_C0) is not
 * included.
 */
void eval_sh_basis(int degree, const float3 &dir, MutableSpan<float> r_basis);

/**
 * An affine transform applied to gaussian splats: positions are transformed by the full matrix,
 * the covariance by its linear part (`M * Sigma * M^T`) and the SH coefficients are rotated by
 * the orthogonal factor of the polar decomposition of the linear part.
 *
 * Rotations and uniform scales (also with mirroring) are handled exactly by transforming the
 * quaternion and scale directly. Non-uniform scale and shear go through an eigen-decomposition of
 * the transformed covariance; the view-dependent color then cannot be represented exactly and is
 * approximated by the rotational part of the transform.
 *
 * Construction precomputes the per-band SH rotation matrices, so build one instance per object
 * rather than per splat.
 */
class GsplatTransform {
  float4x4 matrix_;
  float3x3 linear_;
  /* Rotation and uniform scale factor when the linear part is a similarity transform. */
  bool is_similarity_ = false;
  bool is_identity_ = false;
  math::Quaternion similarity_rotation_ = math::Quaternion::identity();
  float similarity_scale_ = 1.0f;
  /* Per-band SH rotation matrices (row-major, (2l+1)x(2l+1)) for bands 1..sh_degree. */
  Vector<Vector<float>> sh_band_matrices_;
  int sh_degree_ = 0;

 public:
  GsplatTransform(const float4x4 &matrix, int sh_degree);

  bool is_identity() const
  {
    return is_identity_;
  }

  float3 transform_position(const float3 &position) const;
  /* Transform the activated scale and the rotation of a single splat in place. */
  void transform_shape(float3 &scale, math::Quaternion &rotation) const;
  /* Rotate the coefficients of degree 1 and above in place. The span must contain the
   * coefficients of all bands up to the degree passed to the constructor. */
  void transform_sh(MutableSpan<float3> coefficients) const;
};

/**
 * Transform all splats of a gaussian splat point cloud in place. Shared by importers and
 * exporters that need to apply axis conversion or object transforms to the geometry itself.
 */
void transform_point_cloud(PointCloud &point_cloud, const float4x4 &matrix);

}  // namespace io::gsplat
}  // namespace blender
