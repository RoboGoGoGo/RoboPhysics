"""Indent a textile-covered elastic pad and record force and seam loading."""

import argparse
from xml.etree import ElementTree

import numpy as np

from robophysics.contact import Stitch
from robophysics.elastic import Elastic, SoftBody
from robophysics.sheet import Material, Sheet
from robophysics.urdf import load_urdf


def run(steps=500):
    r = load_urdf(
        ElementTree.fromstring("""<robot name="tester"><link name="base"/>
    <link name="probe"><inertial><mass value=".05"/>
    <inertia ixx=".00001" iyy=".00001" izz=".00001" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><geometry><sphere radius=".008"/></geometry></collision></link>
    <joint type="prismatic" name="slide"><parent link="base"/><child link="probe"/>
    <axis xyz="0 0 1"/><limit lower=".02" upper=".05" velocity="1" effort="4"/></joint>
    </robot>"""),
        gravity=(0, 0, 0),
    )
    pad = SoftBody.block(
        (0.04, 0.04, 0.02),
        (4, 4, 2),
        Elastic(850, 13000, 24000),
        origin=(-0.02, -0.02, 0),
        split="alternating",
    )
    pad.pinned[:] = pad.x[:, 2] == 0.0
    faces = pad.surface[0]
    top = faces[(pad.x[faces, 2] == 0.02).all(axis=1)]
    ids, indices = np.unique(top.ravel(), return_inverse=True)
    skin = Sheet(pad.x[ids], indices.reshape(-1, 3), Material(0.21, 0.001, 800, 0.0001))
    stitches = [Stitch("skin", i, "pad", int(j)) for i, j in enumerate(ids)]
    q, v = np.array([0.029]), np.zeros(1)
    dt = 0.0001
    history = []
    for i in range(steps):
        target = 0.029 - 0.003 * min(1.0, i / 200.0)
        effort = np.clip(650 * (target - q) - 5 * v, -4, 4)
        q, v, hits = r.step_materials(
            q, v, effort, dt, {"pad": pad, "skin": skin}, stitches=stitches, iterations=12
        )
        loads = [-sum(c.impulse[2] for c in hits[k]) / dt for k in ("skin", "pad")]
        history.append(
            [
                i * dt,
                target,
                effort[0],
                q[0],
                v[0],
                *loads,
                np.linalg.norm(hits.stitch_impulses, axis=1).max() / dt,
                np.linalg.norm(skin.x - pad.x[ids], axis=1).max(),
            ]
        )
    return np.array(history)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output")
    result = run()
    np.savetxt(
        p.parse_args().output,
        result,
        delimiter=",",
        header="start_s,target_m,effort_N,end_m,end_m_s,skin_N,pad_N,max_seam_N,max_gap_m",
    )
    print(
        "Peak probe load (N)", result[:, 5:7].sum(1).max(), "max seam gap (m)", result[:, -1].max()
    )
