"""Cross-check visualizer/physics.js against the Python golden-rule code (needs node)."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from sysbath import toy
from sysbath.protocol import Params

JS = Path(__file__).resolve().parents[1] / "visualizer" / "physics.js"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def js_analyze(E, cfg):
    script = f"""
      const P = require({json.dumps(str(JS))});
      const cfg = {json.dumps(cfg)};
      if (cfg.beta === null) cfg.beta = Infinity;
      const a = P.analyze({json.dumps(E)}, cfg);
      console.log(JSON.stringify({{pi: Array.from(a.pi), gap: a.gap, target: a.target}}));
    """
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


@pytest.mark.parametrize("beta", [0.5, 1.0, 2.0, None])
@pytest.mark.parametrize("sigma", [1.0, 4.0])
def test_qubit_matches_python_golden_rule(beta, sigma):
    b = np.inf if beta is None else beta
    p = Params(alpha=0.05, sigma=sigma, beta=b, omega_max=2.0)
    js = js_analyze([0.0, 1.0], {"mode": "uniform", "alpha": 0.05, "sigma": sigma, "beta": beta, "omegaMax": 2.0})
    pe, pg = js["pi"][1], js["pi"][0]
    assert pe / pg == pytest.approx(toy.predicted_ratio(1.0, p), rel=1e-6, abs=1e-14)
    # population relaxation rate = Gamma_up + Gamma_down = 2 x the coherence gap in toy.py
    assert js["gap"] == pytest.approx(2 * toy.predicted_gap(1.0, p), rel=1e-6)


def test_fixed_omega_matches_python():
    p = Params(alpha=0.05, sigma=4.0, beta=1.0, omega_max=2.0, omega_fixed=1.2)
    js = js_analyze([0.0, 1.0], {"mode": "fixed", "omega": 1.2, "alpha": 0.05, "sigma": 4.0, "beta": 1.0, "omegaMax": 2.0})
    assert js["gap"] == pytest.approx(2 * toy.predicted_gap(1.0, p), rel=1e-6)


def test_multilevel_fixed_point_approaches_gibbs():
    E = [0.0, 0.35, 0.9, 1.0, 1.7]
    errs = []
    for sigma in (1.0, 2.0, 4.0):
        js = js_analyze(E, {"mode": "uniform", "alpha": 0.05, "sigma": sigma, "beta": 1.0, "omegaMax": 2.0})
        errs.append(0.5 * np.abs(np.array(js["pi"]) - np.array(js["target"])).sum())
    assert errs[0] > errs[1] > errs[2]
