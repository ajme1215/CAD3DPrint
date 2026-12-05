"""Built-in parametric sample CAD parts for Phase 1 demonstration and testing."""

from __future__ import annotations

from cad_core.modeling.document import PartDocument
from cad_core.modeling.features import (
    ChamferFeature,
    EdgeSelector,
    ExtrudeDirection,
    ExtrudeFeature,
    FilletFeature,
    OperationType,
    RevolveFeature,
    SketchFeature,
)
from cad_core.modeling.planes import SketchPlane
from cad_core.sketch.constraints import (
    DiameterConstraint,
    EqualConstraint,
    HorizontalConstraint,
    HorizontalDistanceConstraint,
    TangentConstraint,
    VerticalConstraint,
    VerticalDistanceConstraint,
)
from cad_core.sketch.solver import Sketch
from cad_core.units import Angle, DocumentUnits, Length


def create_mounting_bracket_document() -> PartDocument:
    """Create the Phase 1 parametric L-Mounting Bracket test part (80 x 50 x 50 mm).

    Demonstrates:
    - Constrained 2D sketching (lines, arcs, circles, horizontal, vertical, tangent, equal, named dims)
    - Extrude (ADD), Cut, Fillet, Chamfer
    - Live parametric rebuild when dimensions change
    """
    doc = PartDocument(name="Mounting Bracket", units=DocumentUnits())

    # 1. Base Plate Sketch (XY plane): 80 x 50 mm with 2 symmetric M6 clearance holes (6.5 mm)
    sk_base = Sketch(id="sk_base", name="Base Plate Sketch")
    pts, _ = sk_base.add_rectangle(
        0.0,
        0.0,
        80.0,
        50.0,
        fix_origin=True,
        width_name="base_width",
        height_name="base_depth",
    )
    p0, p1 = pts[0], pts[1]

    c1_pt = sk_base.add_point(15.0, 18.0)
    c2_pt = sk_base.add_point(65.0, 18.0)
    hole1 = sk_base.add_circle(c1_pt, 3.25)
    hole2 = sk_base.add_circle(c2_pt, 3.25)

    sk_base.add_constraint(
        HorizontalDistanceConstraint("h_off_1", p0.id, c1_pt.id, Length.from_mm(15.0), name="hole_inset")
    )
    sk_base.add_constraint(
        VerticalDistanceConstraint("v_off_1", p0.id, c1_pt.id, Length.from_mm(18.0), name="hole_y")
    )
    sk_base.add_constraint(
        HorizontalDistanceConstraint("h_off_2", c2_pt.id, p1.id, Length.from_mm(15.0))
    )
    sk_base.add_constraint(
        VerticalDistanceConstraint("v_off_2", p0.id, c2_pt.id, Length.from_mm(18.0))
    )
    sk_base.add_constraint(DiameterConstraint("hole_dia", hole1.id, Length.from_mm(6.5), name="hole_diameter"))
    sk_base.add_constraint(EqualConstraint("holes_eq", hole1.id, hole2.id))

    doc.add_feature(SketchFeature(id="sk_base", name="Base Plate Sketch", plane=SketchPlane.XY(), sketch=sk_base))
    doc.add_feature(
        ExtrudeFeature(
            id="ext_base",
            name="Base Extrude",
            sketch_id="sk_base",
            distance=Length.from_mm(10.0),
            operation=OperationType.NEW_BODY,
            direction=ExtrudeDirection.NORMAL,
        )
    )

    # 2. Upright Flange Sketch on XZ plane offset to y = 50 mm, extruded -Y (NORMAL on XZ) by 10 mm
    sk_flange = Sketch(id="sk_flange", name="Upright Flange Sketch")
    f0 = sk_flange.add_point(0.0, 10.0, fixed=True)
    f1 = sk_flange.add_point(80.0, 10.0)
    f2 = sk_flange.add_point(80.0, 30.0)
    f3 = sk_flange.add_point(60.0, 30.0)
    f4 = sk_flange.add_point(20.0, 30.0)
    f5 = sk_flange.add_point(0.0, 30.0)
    fc = sk_flange.add_point(40.0, 30.0)

    l_bot = sk_flange.add_line(f0, f1)
    l_r = sk_flange.add_line(f1, f2)
    l_sr = sk_flange.add_line(f2, f3)
    arch = sk_flange.add_arc(fc, f3, f4, ccw=True)
    l_sl = sk_flange.add_line(f4, f5)
    l_l = sk_flange.add_line(f5, f0)
    bore = sk_flange.add_circle(fc, 9.0)

    sk_flange.add_constraint(HorizontalConstraint("fl_h_bot", l_bot.id))
    sk_flange.add_constraint(VerticalConstraint("fl_v_r", l_r.id))
    sk_flange.add_constraint(VerticalConstraint("fl_v_l", l_l.id))
    sk_flange.add_constraint(HorizontalConstraint("fl_h_sr", l_sr.id))
    sk_flange.add_constraint(HorizontalConstraint("fl_h_sl", l_sl.id))

    sk_flange.add_constraint(
        HorizontalDistanceConstraint("fl_w", f0.id, f1.id, Length.from_mm(80.0), name="flange_width")
    )
    sk_flange.add_constraint(
        VerticalDistanceConstraint("fl_sh_r", f1.id, f2.id, Length.from_mm(20.0), name="shoulder_height")
    )
    sk_flange.add_constraint(
        VerticalDistanceConstraint("fl_sh_l", f0.id, f5.id, Length.from_mm(20.0))
    )
    sk_flange.add_constraint(HorizontalDistanceConstraint("fl_cx", f0.id, fc.id, Length.from_mm(40.0)))
    sk_flange.add_constraint(VerticalDistanceConstraint("fl_cy", f0.id, fc.id, Length.from_mm(20.0)))
    sk_flange.add_constraint(HorizontalDistanceConstraint("fl_arc_r", fc.id, f3.id, Length.from_mm(20.0)))
    sk_flange.add_constraint(DiameterConstraint("fl_bore", bore.id, Length.from_mm(18.0), name="bore_diameter"))

    doc.add_feature(
        SketchFeature(id="sk_flange", name="Upright Flange Sketch", plane=SketchPlane.XZ(offset_y=50.0), sketch=sk_flange)
    )
    doc.add_feature(
        ExtrudeFeature(
            id="ext_flange",
            name="Flange Extrude",
            sketch_id="sk_flange",
            distance=Length.from_mm(10.0),
            operation=OperationType.ADD,
            direction=ExtrudeDirection.NORMAL,
        )
    )

    # 3. Counterbore Recess Cut on front face of flange (y = 40.0 mm, extrude +Y into flange)
    sk_cbore = Sketch(id="sk_cbore", name="Counterbore Sketch")
    cb_center = sk_cbore.add_point(40.0, 30.0, fixed=True)
    cb_circ = sk_cbore.add_circle(cb_center, 13.0)
    sk_cbore.add_constraint(
        DiameterConstraint("cb_dia", cb_circ.id, Length.from_mm(26.0), name="cbore_diameter")
    )

    doc.add_feature(
        SketchFeature(
            id="sk_cbore",
            name="Counterbore Sketch",
            plane=SketchPlane.XZ(offset_y=40.0),
            sketch=sk_cbore,
        )
    )
    doc.add_feature(
        ExtrudeFeature(
            id="cut_cbore",
            name="Counterbore Cut",
            sketch_id="sk_cbore",
            distance=Length.from_mm(3.5),
            operation=OperationType.CUT,
            direction=ExtrudeDirection.REVERSE,
        )
    )

    # 4. Structural vertical corner fillets & bottom base perimeter chamfer
    doc.add_feature(
        FilletFeature(
            id="fillet_corners",
            name="Corner Fillets",
            radius=Length.from_mm(2.5),
            edge_selector=EdgeSelector.VERTICAL_EDGES,
        )
    )
    doc.add_feature(
        ChamferFeature(
            id="chamfer_bottom",
            name="Base Edge Chamfer",
            distance=Length.from_mm(1.0),
            edge_selector=EdgeSelector.BOTTOM_EDGES,
        )
    )
    return doc


def create_flanged_pulley_document() -> PartDocument:
    """Create a secondary parametric part: Revolved Flanged Pulley with B-Spline hub transition."""
    doc = PartDocument(name="Flanged Pulley", units=DocumentUnits())

    # Cross-section profile on XZ plane (u = radial distance >= 8 mm, v = Z height 0..24 mm)
    sk_prof = Sketch(id="sk_profile", name="Pulley Section (Spline)")
    p0 = sk_prof.add_point(8.0, 0.0, fixed=True)
    p1 = sk_prof.add_point(28.0, 0.0)
    p2 = sk_prof.add_point(28.0, 4.0)
    p3 = sk_prof.add_point(22.0, 6.0)
    p4 = sk_prof.add_point(21.0, 12.0)
    p5 = sk_prof.add_point(22.0, 18.0)
    p6 = sk_prof.add_point(28.0, 20.0)
    p7 = sk_prof.add_point(28.0, 24.0)
    p8 = sk_prof.add_point(8.0, 24.0)

    l0 = sk_prof.add_line(p0, p1)
    l1 = sk_prof.add_line(p1, p2)
    sp = sk_prof.add_spline([p2, p3, p4, p5, p6], degree=3)
    l2 = sk_prof.add_line(p6, p7)
    l3 = sk_prof.add_line(p7, p8)
    l4 = sk_prof.add_line(p8, p0)

    sk_prof.add_constraint(HorizontalConstraint("p_h0", l0.id))
    sk_prof.add_constraint(VerticalConstraint("p_v1", l1.id))
    sk_prof.add_constraint(VerticalConstraint("p_v2", l2.id))
    sk_prof.add_constraint(HorizontalConstraint("p_h3", l3.id))
    sk_prof.add_constraint(VerticalConstraint("p_v4", l4.id))
    sk_prof.add_constraint(HorizontalDistanceConstraint("p_od", p0.id, p1.id, Length.from_mm(20.0), name="radial_span"))
    sk_prof.add_constraint(VerticalDistanceConstraint("p_ht", p0.id, p8.id, Length.from_mm(24.0), name="pulley_height"))

    doc.add_feature(SketchFeature(id="sk_profile", name="Pulley Section", plane=SketchPlane.XZ(), sketch=sk_prof))
    doc.add_feature(
        RevolveFeature(
            id="rev_pulley",
            name="Pulley Revolve",
            sketch_id="sk_profile",
            axis_origin_2d=(0.0, 0.0),
            axis_dir_2d=(0.0, 1.0),
            angle=Angle.from_degrees(360.0),
            operation=OperationType.NEW_BODY,
        )
    )

    # Keyway slot cut
    sk_key = Sketch(id="sk_keyway", name="Keyway Slot")
    sk_key.add_rectangle(-2.5, 6.0, 5.0, 5.0, fix_origin=True, width_name="key_width", height_name="key_depth")
    doc.add_feature(SketchFeature(id="sk_keyway", name="Keyway Sketch", plane=SketchPlane.XY(), sketch=sk_key))
    doc.add_feature(
        ExtrudeFeature(
            id="cut_keyway",
            name="Keyway Cut",
            sketch_id="sk_keyway",
            distance=Length.from_mm(24.0),
            operation=OperationType.CUT,
        )
    )

    doc.add_feature(
        ChamferFeature(
            id="chamfer_pulley",
            name="Top/Bottom Chamfer",
            distance=Length.from_mm(0.8),
            edge_selector=EdgeSelector.TOP_EDGES,
        )
    )
    return doc
