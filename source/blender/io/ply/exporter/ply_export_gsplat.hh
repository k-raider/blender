/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup ply
 */

#pragma once

#include "BLI_math_matrix_types.hh"
#include "BLI_span.hh"

#include "ply_data.hh"

namespace blender {

struct Depsgraph;
struct PLYExportParams;
struct PointCloud;

namespace io::ply {

/** A gaussian splat point cloud and the transform to apply to it when exporting. */
struct GsplatExportSource {
  const PointCloud *point_cloud = nullptr;
  float4x4 transform = float4x4::identity();
};

/**
 * Fill the PLY data with the given gaussian splats, in the vertex layout of the original 3DGS
 * implementation (all floats):
 *
 * `x y z nx ny nz f_dc_0..2 f_rest_0..3N-1 opacity scale_0..2 rot_0..3`
 *
 * Normals are written as zeros, `f_rest` is channel-major, opacity and scale are stored before
 * activation (logit and log) and rotation is (w, x, y, z). The SH degree of the file is the highest
 * degree of all sources; sources with fewer coefficients are padded with zeros.
 */
void gsplat_to_plydata(Span<GsplatExportSource> sources, PlyData &r_ply_data);

/**
 * Load all gaussian splat point clouds that are included in the export into the PLY data.
 * Returns false if there are none, in which case the PLY data is left untouched and a regular
 * mesh export should be done instead.
 */
bool load_gsplat_plydata(PlyData &r_ply_data,
                         Depsgraph *depsgraph,
                         const PLYExportParams &export_params);

}  // namespace io::ply
}  // namespace blender
