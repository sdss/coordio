#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-26
# @Filename: test_extraction.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

from __future__ import annotations

import numpy
import pytest

from coordio import extraction


# Fractional parts are different in x and y so that swapped axes are detected.
SOURCES = [(100.1, 100.9), (300.7, 100.2), (100.4, 300.6)]
SIGMA_X = 3
SIGMA_Y = 4


@pytest.fixture
def image():
    rng = numpy.random.default_rng(0)
    yy, xx = numpy.mgrid[0:400, 0:400]

    data = rng.normal(100, 2, (400, 400))
    for x, y in SOURCES:
        data += 8000 * numpy.exp(
            -((xx - x) ** 2 / 2 / SIGMA_X**2 + (yy - y) ** 2 / 2 / SIGMA_Y**2)
        )

    return data


def test_extract_marginal(image):
    detections = extraction.extract_marginal(image)

    assert len(detections) == len(SOURCES)

    for x, y in SOURCES:
        distance = numpy.hypot(detections.x - x, detections.y - y)
        row = detections.loc[distance.idxmin()]

        assert row.x1 == pytest.approx(x, abs=0.05)
        assert row.y1 == pytest.approx(y, abs=0.05)
        assert row.xstd == pytest.approx(SIGMA_X, abs=0.15)
        assert row.ystd == pytest.approx(SIGMA_Y, abs=0.15)


def test_extract_marginal_plot(image, tmp_path, monkeypatch):
    """The plotted marginals must match the axis of the fit they are shown with."""

    detections = extraction.extract_marginal(image)

    marginals = []
    get_marginal = extraction.get_marginal

    def record_marginal(*args, **kwargs):
        marginals.append(get_marginal(*args, **kwargs))
        return marginals[-1]

    plot = tmp_path / "plot.pdf"
    with extraction.PdfPages(str(plot)) as pdf:
        monkeypatch.setattr(extraction, "get_marginal", record_marginal)
        extraction._plot_one_page(pdf, image - 100, detections, 51, 9)

    assert plot.exists()
    assert len(marginals) == 2 * len(SOURCES)

    # Marginals are plotted in x, y order. The distribution is wider along y.
    for x_marginal, y_marginal in zip(marginals[::2], marginals[1::2]):
        assert (x_marginal > 0.5).sum() < (y_marginal > 0.5).sum()
