/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "testing/testing.h"

#include <string>

#include <cmath>

#include "BLI_array.hh"
#include "BLI_math_euler.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_quaternion.hh"
#include "BLI_math_rotation_c.hh"
#include "BLI_math_solvers.hh"
#include "BLI_path_utils.hh"
#include "BLI_string.hh"

#include "BKE_appdir.hh"
#include "BKE_attribute.hh"
#include "BKE_gtest_setup.hh"
#include "BKE_lib_id.hh"
#include "BKE_pointcloud.hh"
#include "BKE_report.hh"

#include "DNA_pointcloud_types.h"

#include "IO_gsplat.hh"
#include "IO_orientation.hh"
#include "IO_ply.hh"

#include "intern/ply_data.hh"
#include "ply_export_data.hh"
#include "ply_export_gsplat.hh"
#include "ply_export_header.hh"
#include "ply_file_buffer_ascii.hh"
#include "ply_file_buffer_binary.hh"

namespace blender::io::ply {

/* Deterministic, non-trivial splat values. Opacity and scale are in activated form, like the
 * importer stores them. */
static PointCloud *create_gsplat_point_cloud(const int num_points, const int sh_degree)
{
  PointCloud *point_cloud = BKE_pointcloud_new_nomain(PointCloudType::GSplat, num_points);
  gsplat::GsplatMutableAttributeAccessor accessor(*point_cloud, sh_degree);
  MutableSpan<float3> positions = accessor.positions_for_write();
  MutableSpan<float4> radiance_base = accessor.radiance_base_for_write();
  MutableSpan<float3> scales = accessor.scales_for_write();
  MutableSpan<math::Quaternion> rotations = accessor.rotations_for_write();
  const Span<MutableSpan<float3>> sh = accessor.sh_for_write();
  for (const int i : positions.index_range()) {
    const float t = float(i);
    positions[i] = float3(1.0f + t, -2.0f + 0.5f * t, 0.25f * t);
    radiance_base[i] = float4(0.1f * t, -0.2f, 0.3f + 0.05f * t, 0.15f + 0.1f * t);
    scales[i] = float3(0.01f + 0.01f * t, 0.02f, 0.05f + 0.002f * t);
    rotations[i] = math::normalize(math::Quaternion(1.0f, 0.1f * t, -0.2f, 0.05f * t));
    for (const int k : sh.index_range()) {
      sh[k][i] = float3(0.01f * k + 0.001f * t, -0.02f * k, 0.03f - 0.001f * k * t);
    }
  }
  accessor.finish();
  return point_cloud;
}

static float3x3 covariance(const float3 &scale, const math::Quaternion &rotation)
{
  float3x3 a = math::from_rotation<float3x3>(rotation);
  a.x_axis() *= scale.x;
  a.y_axis() *= scale.y;
  a.z_axis() *= scale.z;
  return a * math::transpose(a);
}

static void expect_matrix_near(const float3x3 &a, const float3x3 &b, const float eps)
{
  for (int col = 0; col < 3; col++) {
    for (int row = 0; row < 3; row++) {
      EXPECT_NEAR(a[col][row], b[col][row], eps) << "col " << col << " row " << row;
    }
  }
}

/* Radiance offset (without DC) of a set of SH coefficients seen from a direction. */
static float3 eval_sh(const Span<float3> coefficients, const int degree, const float3 &dir)
{
  Array<float> basis(gsplat::dimension_for_degree(degree));
  gsplat::eval_sh_basis(degree, math::normalize(dir), basis);
  float3 result(0.0f);
  for (const int k : basis.index_range()) {
    result += basis[k] * coefficients[k];
  }
  return result;
}

class io_ply_export_gsplat : public testing::Test {
 public:
  static void SetUpTestSuite()
  {
    bke::gtest_setup();
  }
  static void TearDownTestSuite()
  {
    bke::gtest_teardown();
  }

  void SetUp() override
  {
    BKE_tempdir_init(nullptr);
    BKE_reports_init(&reports_, RPT_STORE);
  }

  void TearDown() override
  {
    BKE_reports_free(&reports_);
    BKE_tempdir_session_purge();
  }

  /* Write the PLY data to a file and import it again as a point cloud. */
  PointCloud *write_and_import(const PlyData &ply_data, const bool ascii)
  {
    const std::string filepath = std::string(BKE_tempdir_session()) + SEP_STR +
                                 (ascii ? "gsplat_ascii.ply" : "gsplat_binary.ply");
    PLYExportParams export_params;
    STRNCPY(export_params.filepath, filepath.c_str());
    export_params.ascii_format = ascii;
    {
      std::unique_ptr<FileBuffer> buffer;
      if (ascii) {
        buffer = std::make_unique<FileBufferAscii>(export_params.filepath);
      }
      else {
        buffer = std::make_unique<FileBufferBinary>(export_params.filepath);
      }
      write_header(*buffer, ply_data, export_params);
      write_vertices(*buffer, ply_data);
      write_faces(*buffer, ply_data);
      write_edges(*buffer, ply_data);
      buffer->close_file();
    }

    PLYImportParams import_params;
    STRNCPY(import_params.filepath, filepath.c_str());
    import_params.reports = &reports_;
    return PLY_import_point_cloud(import_params);
  }

  void round_trip(const int sh_degree, const bool ascii)
  {
    PointCloud *original = create_gsplat_point_cloud(5, sh_degree);
    PlyData ply_data;
    const GsplatExportSource source{original, float4x4::identity()};
    gsplat_to_plydata({source}, ply_data);
    PointCloud *imported = write_and_import(ply_data, ascii);
    ASSERT_NE(imported, nullptr);
    EXPECT_EQ(imported->type, PointCloudType::GSplat);
    ASSERT_EQ(imported->totpoint, original->totpoint);

    /* ASCII output is printed with limited precision. */
    const float eps = ascii ? 1e-4f : 1e-6f;
    const gsplat::GsplatAttributeReader a(*original);
    const gsplat::GsplatAttributeReader b(*imported);
    EXPECT_EQ(b.sh_degree(), sh_degree);
    for (const int i : IndexRange(original->totpoint)) {
      for (int c = 0; c < 3; c++) {
        EXPECT_NEAR(a.positions()[i][c], b.positions()[i][c], eps);
        EXPECT_NEAR(a.radiance_base()[i][c], b.radiance_base()[i][c], eps);
        /* Scale goes through log/exp: compare relative. */
        EXPECT_NEAR(b.scales()[i][c] / a.scales()[i][c], 1.0f, 1e-4f);
      }
      EXPECT_NEAR(a.radiance_base()[i].w, b.radiance_base()[i].w, 1e-4f);
      const float4 qa = float4(a.rotations()[i]);
      const float4 qb = float4(b.rotations()[i]);
      for (int c = 0; c < 4; c++) {
        EXPECT_NEAR(qa[c], qb[c], eps);
      }
      for (const int k : a.sh().index_range()) {
        for (int c = 0; c < 3; c++) {
          EXPECT_NEAR(a.sh()[k][i][c], b.sh()[k][i][c], eps)
              << "coefficient " << k << " channel " << c << " point " << i;
        }
      }
    }

    BKE_id_free(nullptr, original);
    BKE_id_free(nullptr, imported);
  }

 protected:
  ReportList reports_;
};

TEST_F(io_ply_export_gsplat, encode_decode_inverse)
{
  using gsplat::OriginalActivationFunctions;
  for (const float raw : {-6.0f, -1.0f, 0.0f, 0.5f, 4.0f}) {
    EXPECT_NEAR(OriginalActivationFunctions::encode_opacity(
                    OriginalActivationFunctions::decode_opacity(raw)),
                raw,
                1e-3f);
    const float3 raw_scale(raw, raw * 0.5f, -raw);
    const float3 round = OriginalActivationFunctions::encode_scale(
        OriginalActivationFunctions::decode_scale(raw_scale));
    for (int c = 0; c < 3; c++) {
      EXPECT_NEAR(round[c], raw_scale[c], 1e-5f);
    }
  }
  /* Fully opaque and transparent values must stay finite. */
  EXPECT_TRUE(std::isfinite(OriginalActivationFunctions::encode_opacity(1.0f)));
  EXPECT_TRUE(std::isfinite(OriginalActivationFunctions::encode_opacity(0.0f)));
  EXPECT_TRUE(std::isfinite(OriginalActivationFunctions::encode_scale(float3(0.0f)).x));
}

TEST_F(io_ply_export_gsplat, property_layout)
{
  PointCloud *point_cloud = create_gsplat_point_cloud(2, 1);
  PlyData ply_data;
  gsplat_to_plydata({GsplatExportSource{point_cloud, float4x4::identity()}}, ply_data);

  EXPECT_EQ(ply_data.vertices.size(), 2);
  EXPECT_EQ(ply_data.vertex_normals.size(), 2);
  EXPECT_TRUE(ply_data.vertex_colors.is_empty());
  EXPECT_TRUE(ply_data.uv_coordinates.is_empty());

  const Vector<std::string> expected = {
      "f_dc_0",  "f_dc_1",  "f_dc_2",  "f_rest_0", "f_rest_1", "f_rest_2", "f_rest_3",
      "f_rest_4", "f_rest_5", "f_rest_6", "f_rest_7", "f_rest_8", "opacity",  "scale_0",
      "scale_1", "scale_2", "rot_0",   "rot_1",    "rot_2",    "rot_3"};
  ASSERT_EQ(ply_data.vertex_custom_attr.size(), expected.size());
  for (const int i : expected.index_range()) {
    EXPECT_EQ(ply_data.vertex_custom_attr[i].name, expected[i]);
    EXPECT_TRUE(ply_data.vertex_custom_attr[i].type().is<float>());
  }

  /* Channel-major: f_rest_<c * 3 + k> holds channel c of coefficient k. */
  const gsplat::GsplatAttributeReader reader(*point_cloud);
  for (int k = 0; k < 3; k++) {
    for (int c = 0; c < 3; c++) {
      const Span<float> values = ply_data.vertex_custom_attr[3 + c * 3 + k].data().typed<float>();
      EXPECT_FLOAT_EQ(values[1], reader.sh()[k][1][c]);
    }
  }
  BKE_id_free(nullptr, point_cloud);
}

TEST_F(io_ply_export_gsplat, round_trip_binary)
{
  for (int degree = 0; degree <= gsplat::MAX_SH_DEGREE; degree++) {
    round_trip(degree, false);
  }
}

TEST_F(io_ply_export_gsplat, round_trip_ascii)
{
  round_trip(3, true);
}

TEST_F(io_ply_export_gsplat, mixed_sh_degrees_are_padded)
{
  PointCloud *low = create_gsplat_point_cloud(2, 1);
  PointCloud *high = create_gsplat_point_cloud(3, 2);
  PlyData ply_data;
  gsplat_to_plydata({GsplatExportSource{low, float4x4::identity()},
                     GsplatExportSource{high, float4x4::identity()}},
                    ply_data);
  EXPECT_EQ(ply_data.vertices.size(), 5);

  /* 8 coefficients per channel. Coefficients 3..7 of the degree 1 cloud are zero. */
  int num_rest = 0;
  for (const PlyCustomAttribute &attr : ply_data.vertex_custom_attr) {
    if (StringRef(attr.name).startswith("f_rest_")) {
      num_rest++;
    }
  }
  EXPECT_EQ(num_rest, 24);
  for (int c = 0; c < 3; c++) {
    for (int k = 3; k < 8; k++) {
      const Span<float> values = ply_data.vertex_custom_attr[3 + c * 8 + k].data().typed<float>();
      EXPECT_EQ(values[0], 0.0f);
      EXPECT_EQ(values[1], 0.0f);
    }
  }
  BKE_id_free(nullptr, low);
  BKE_id_free(nullptr, high);
}

/* A rotation, uniform scale and translation must transform positions and covariance exactly, and
 * the radiance seen from a direction must equal the original radiance seen from the
 * corresponding untransformed direction. */
static void check_transform(const float4x4 &matrix, const int sh_degree, const float sh_eps)
{
  PointCloud *point_cloud = create_gsplat_point_cloud(4, sh_degree);
  const gsplat::GsplatAttributeReader reader(*point_cloud);
  const gsplat::GsplatTransform transform(matrix, sh_degree);
  const float3x3 linear = float3x3(matrix);
  const int dimension = gsplat::dimension_for_degree(sh_degree);

  /* Orthogonal factor used for the view-dependent color. */
  float3x3 u, v;
  float3 s;
  BLI_svd_m3(linear.ptr(), u.ptr(), s, v.ptr());
  const float3x3 orthogonal = u * math::transpose(v);

  for (const int i : IndexRange(point_cloud->totpoint)) {
    const float3 position = transform.transform_position(reader.positions()[i]);
    const float3 expected_position = math::transform_point(matrix, reader.positions()[i]);
    for (int c = 0; c < 3; c++) {
      EXPECT_NEAR(position[c], expected_position[c], 1e-5f);
    }

    float3 scale = reader.scales()[i];
    math::Quaternion rotation = reader.rotations()[i];
    transform.transform_shape(scale, rotation);
    const float3x3 expected_covariance = linear *
                                         covariance(reader.scales()[i], reader.rotations()[i]) *
                                         math::transpose(linear);
    expect_matrix_near(covariance(scale, rotation), expected_covariance, 1e-6f);

    Array<float3> original_sh(dimension);
    for (const int k : IndexRange(dimension)) {
      original_sh[k] = reader.sh()[k][i];
    }
    Array<float3> sh = original_sh;
    transform.transform_sh(sh);
    for (const float3 dir : {float3(0.3f, -0.5f, 0.8f),
                             float3(1.0f, 0.0f, 0.0f),
                             float3(-0.2f, 0.9f, -0.4f),
                             float3(0.0f, 0.0f, -1.0f)})
    {
      const float3 expected = eval_sh(original_sh, sh_degree, dir);
      const float3 actual = eval_sh(sh, sh_degree, orthogonal * math::normalize(dir));
      for (int c = 0; c < 3; c++) {
        EXPECT_NEAR(actual[c], expected[c], sh_eps) << "point " << i << " channel " << c;
      }
    }
  }
  BKE_id_free(nullptr, point_cloud);
}

TEST_F(io_ply_export_gsplat, transform_axis_conversion)
{
  /* Blender (+Y forward, +Z up) to the common 3DGS convention (-Z forward, +Y up). */
  float3x3 axes;
  mat3_from_axis_conversion(IO_AXIS_Y, IO_AXIS_Z, IO_AXIS_NEGATIVE_Z, IO_AXIS_Y, axes.ptr());
  for (int degree = 0; degree <= gsplat::MAX_SH_DEGREE; degree++) {
    check_transform(float4x4(axes), degree, 1e-5f);
  }
}

TEST_F(io_ply_export_gsplat, transform_rotation_scale_translation)
{
  const float4x4 matrix = math::from_loc_rot_scale<float4x4>(
      float3(1.0f, -2.0f, 3.0f),
      math::to_quaternion(math::EulerXYZ(0.3f, -1.1f, 2.0f)),
      float3(2.5f));
  for (int degree = 0; degree <= gsplat::MAX_SH_DEGREE; degree++) {
    check_transform(matrix, degree, 1e-5f);
  }
}

TEST_F(io_ply_export_gsplat, transform_mirror)
{
  const float4x4 matrix = math::from_scale<float4x4>(float3(-1.0f, 1.0f, 1.0f));
  check_transform(matrix, 3, 1e-5f);
}

TEST_F(io_ply_export_gsplat, transform_non_uniform_scale)
{
  /* Covariance must still be exact; the SH can only follow the rotational part. */
  const float4x4 matrix = math::from_loc_rot_scale<float4x4>(
      float3(0.0f), math::to_quaternion(math::EulerXYZ(0.5f, 0.2f, -0.7f)), float3(1.0f, 3.0f, 0.5f));
  check_transform(matrix, 3, 1e-5f);
}

TEST_F(io_ply_export_gsplat, identity_transform_is_exact)
{
  const gsplat::GsplatTransform transform(float4x4::identity(), 3);
  EXPECT_TRUE(transform.is_identity());
  float3 scale(0.1f, 0.2f, 0.3f);
  math::Quaternion rotation = math::normalize(math::Quaternion(0.9f, 0.1f, 0.2f, 0.3f));
  const float3 scale_before = scale;
  const math::Quaternion rotation_before = rotation;
  transform.transform_shape(scale, rotation);
  EXPECT_EQ(scale, scale_before);
  EXPECT_EQ(float4(rotation), float4(rotation_before));
}

}  // namespace blender::io::ply
