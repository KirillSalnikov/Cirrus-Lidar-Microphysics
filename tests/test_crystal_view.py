"""Independent checks for the browser's section plane and watertight OBJ output."""

from collections import Counter
import json
import shutil
import subprocess

import numpy as np
import pytest

from cirrus.forms import forms_catalog
from cirrus.habits import COLUMN, HOLLOW, ROSETTE
from cirrus.lidar import ROOT
from cirrus.morphology import measure


@pytest.fixture(scope="module")
def renders():
    node = shutil.which("node")
    if not node:
        pytest.skip("Optional JavaScript check needs Node.js")
    script = (
        (ROOT / "web/raster.js").read_text()
        + """
import {readFileSync} from "node:fs";
const meshes=JSON.parse(readFileSync(0,"utf8"));
const results=meshes.map(faces=>{
  const front=faces.map(f=>f.map(([x,y,z])=>[155.5+x,155.5-z,-y]));
  const slice=visibility(front,311,311,true);
  const midplane=Array.from(slice.filter((_,p)=>p%311===155));
  const top=visibility(front,311,311);
  const reverse=visibility([...front].reverse(),311,311);
  const area=panels(faces).reduce((a,p)=>a+p.area,0);
  return {obj:wavefront(faces), area, midplane,
    coverage:top.every((v,p)=>(v<0)===(reverse[p]<0))};
});
console.log(JSON.stringify(results));
"""
    )
    out = subprocess.run(
        [node, "--input-type=module", "-e", script],
        input=json.dumps([f["vertices_um"] for f in forms_catalog()["families"]]),
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(out.stdout)


def test_center_cut_distinguishes_hollow_and_solid_columns(renders):
    solid = np.array(renders[COLUMN]["midplane"])
    hollow = np.array(renders[HOLLOW]["midplane"])
    # -1 is air, -2 is a cut through ice, >=0 is a visible triangle beyond
    # the cutting plane. Both columns have the same outer dimensions.
    assert solid[0] == hollow[0] == -1
    assert solid[155] == hollow[155] == -2
    for dz in (-110, 110):
        assert solid[155 + dz] == -2
        assert hollow[155 + dz] >= 0
    assert np.array_equal(hollow == -2, (hollow == -2)[::-1])


def test_export_preserves_components_winding_and_units(renders):
    for family, render in zip(forms_catalog()["families"], renders, strict=True):
        assert render["coverage"]
        obj = render["obj"]
        assert obj.startswith("# Cirrus Lab · units: micrometres")
        assert obj.count("\no ice_") == (6 if family["kind"] == ROSETTE else 1)
        vertices, ids = [], []
        for line in obj.splitlines():
            if line.startswith("v "):
                vertices.append(list(map(float, line.split()[1:])))
            if line.startswith("f "):
                ids.append(list(map(int, line.split()[1:])))
        edges = Counter(
            (a, b) for face in ids for a, b in zip(face, face[1:] + face[:1], strict=True)
        )
        assert all(n == 1 and edges[b, a] == 1 for (a, b), n in edges.items())
        assert len(ids) == len(family["vertices_um"])
        faces = np.array(vertices)[np.array(ids) - 1]
        volume, _ = measure(np.array(family["vertices_um"]))
        assert measure(faces)[0] == pytest.approx(volume)
        a, b, c = faces.transpose(1, 0, 2)
        assert np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() * 0.5 == pytest.approx(
            render["area"]
        )
