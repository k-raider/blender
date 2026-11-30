/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup ply
 */

#include <memory>
#include <string>

#include "ply_export_gsplat.hh"

#include "BLI_array.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_quaternion.hh"
#include "BLI_math_rotation_c.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "BKE_object.hh"
#include "BKE_report.hh"

#include "DNA_mesh_types.h"

#include "DEG_depsgraph_query.hh"

#include "DNA_layer_types.h"
#include "DNA_object_types.h"
#include "DNA_pointcloud_types.h"

#include "IO_gsplat.hh"
#include "IO_orientation.hh"
#include "IO_ply.hh"

namespace blender::io::ply {

void gsplat_to_plydata(const Span<GsplatExportSource> sources, PlyData &r_ply_data)
{
  using gsplat::OriginalActivationFunctions;

  Vector<std::unique_ptr<gsplat::GsplatAttributeReader>> readers;
  int sh_degree = 0;
  int64_t total_size = 0;
  for (const GsplatExportSource &source : sources) {
    readers.append(std::make_unique<gsplat::GsplatAttributeReader>(*source.point_cloud));
    sh_degree = std::max(sh_degree, readers.last()->sh_degree());
    total_size += readers.last()->size();
  }
  const int num_coefficients = gsplat::dimension_for_degree(sh_degree);

  const int64_t vertex_start = r_ply_data.vertices.size();
  BLI_assert(r_ply_data.vertex_custom_attr.is_empty());
  r_ply_data.vertices.resize(vertex_start + total_size);
  /* The reference layout has normals; they are unused and always zero. */
  r_ply_data.vertex_normals.resize(vertex_start + total_size, float3(0.0f));

  /* Property order matters for some readers, keep the order of the reference implementation. */
  const int64_t attr_size = vertex_start + total_size;
  auto add_attribute = [&](const std::string &name) {
    r_ply_data.vertex_custom_attr.append(PlyCustomAttribute(name, attr_size));
  };
  for (int channel = 0; channel < 3; channel++) {
    add_attribute("f_dc_" + std::to_string(channel));
  }
  for (int i = 0; i < 3 * num_coefficients; i++) {
    add_attribute("f_rest_" + std::to_string(i));
  }
  add_attribute("opacity");
  for (int axis = 0; axis < 3; axis++) {
    add_attribute("scale_" + std::to_string(axis));
  }
  for (int component = 0; component < 4; component++) {
    add_attribute("rot_" + std::to_string(component));
  }

  /* Get the spans only after all attributes were added, appending may reallocate. */
  Vector<MutableSpan<float>> columns;
  for (PlyCustomAttribute &attr : r_ply_data.vertex_custom_attr) {
    columns.append(attr.data_for_write().typed<float>());
  }
  const Span<MutableSpan<float>> f_dc = columns.as_span().slice(0, 3);
  const Span<MutableSpan<float>> f_rest = columns.as_span().slice(3, 3 * num_coefficients);
  const MutableSpan<float> opacity = columns[3 + 3 * num_coefficients];
  const Span<MutableSpan<float>> scale = columns.as_span().slice(4 + 3 * num_coefficients, 3);
  const Span<MutableSpan<float>> rot = columns.as_span().slice(7 + 3 * num_coefficients, 4);

  int64_t offset = vertex_start;
  for (const int source_index : sources.index_range()) {
    const gsplat::GsplatAttributeReader &reader = *readers[source_index];
    const int source_coefficients = gsplat::dimension_for_degree(reader.sh_degree());
    const gsplat::GsplatTransform transform(sources[source_index].transform, reader.sh_degree());

    threading::parallel_for(IndexRange(reader.size()), 4096, [&](const IndexRange range) {
      Array<float3> sh(source_coefficients);
      for (const int i : range) {
        const int64_t dst = offset + i;
        r_ply_data.vertices[dst] = transform.transform_position(reader.positions()[i]);

        const float4 radiance_base = reader.radiance_base()[i];
        for (int channel = 0; channel < 3; channel++) {
          f_dc[channel][dst] = radiance_base[channel];
        }
        opacity[dst] = OriginalActivationFunctions::encode_opacity(radiance_base.w);

        float3 splat_scale = reader.scales()[i];
        math::Quaternion splat_rotation = math::normalize(reader.rotations()[i]);
        transform.transform_shape(splat_scale, splat_rotation);
        const float3 encoded_scale = OriginalActivationFunctions::encode_scale(splat_scale);
        for (int axis = 0; axis < 3; axis++) {
          scale[axis][dst] = encoded_scale[axis];
        }
        rot[0][dst] = splat_rotation.w;
        rot[1][dst] = splat_rotation.x;
        rot[2][dst] = splat_rotation.y;
        rot[3][dst] = splat_rotation.z;

        /* Channel-major: all red coefficients, then all green, then all blue. Coefficients the
         * source does not have stay zero. */
        if (source_coefficients > 0) {
          for (int k = 0; k < source_coefficients; k++) {
            sh[k] = reader.sh()[k][i];
          }
          transform.transform_sh(sh);
          for (int k = 0; k < source_coefficients; k++) {
            for (int channel = 0; channel < 3; channel++) {
              f_rest[channel * num_coefficients + k][dst] = sh[k][channel];
            }
          }
        }
      }
    });
    offset += reader.size();
  }
}

bool load_gsplat_plydata(PlyData &r_ply_data,
                         Depsgraph *depsgraph,
                         const PLYExportParams &export_params)
{
  DEGObjectIterSettings deg_iter_settings{};
  deg_iter_settings.depsgraph = depsgraph;
  deg_iter_settings.flags = DEG_ITER_OBJECT_FLAG_LINKED_DIRECTLY |
                            DEG_ITER_OBJECT_FLAG_LINKED_VIA_SET | DEG_ITER_OBJECT_FLAG_VISIBLE |
                            DEG_ITER_OBJECT_FLAG_DUPLI;

  /* Axis conversion and global scale are applied after the object transform. */
  float3x3 axes_transform = float3x3::identity();
  mat3_from_axis_conversion(
      export_params.forward_axis, export_params.up_axis, IO_AXIS_Y, IO_AXIS_Z, axes_transform.ptr());
  const float4x4 global_transform = math::from_scale<float4x4>(
                                        float3(export_params.global_scale)) *
                                    float4x4(axes_transform);

  Vector<GsplatExportSource> sources;
  int skipped_meshes = 0;

  DEG_OBJECT_ITER_BEGIN (&deg_iter_settings, object) {
    if (export_params.export_selected_objects && !(object->base_flag & BASE_SELECTED)) {
      continue;
    }
    const Object *obj_eval = DEG_get_evaluated(depsgraph, object);
    if (object->type == OB_MESH) {
      /* Objects whose geometry nodes only output splats still have an (empty) mesh. */
      const Mesh *mesh = BKE_object_get_evaluated_mesh(obj_eval);
      if (mesh && mesh->verts_num > 0) {
        skipped_meshes++;
      }
      continue;
    }
    if (object->type != OB_POINTCLOUD) {
      continue;
    }
    /* The evaluated point cloud stays valid for the lifetime of the depsgraph, also for
     * instances, so it can be referenced after the iteration. */
    const PointCloud *point_cloud = id_cast<const PointCloud *>(obj_eval->data);
    if (point_cloud == nullptr || point_cloud->type != PointCloudType::GSplat) {
      continue;
    }
    sources.append({point_cloud, global_transform * obj_eval->object_to_world()});
  }
  DEG_OBJECT_ITER_END;

  if (sources.is_empty()) {
    return false;
  }

  if (skipped_meshes > 0) {
    BKE_reportf(export_params.reports,
                RPT_WARNING,
                "PLY Export: %d mesh object(s) skipped, a PLY file with Gaussian splats cannot "
                "contain meshes",
                skipped_meshes);
  }

  gsplat_to_plydata(sources, r_ply_data);
  return true;
}

}  // namespace blender::io::ply
