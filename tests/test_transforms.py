#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-22
# @Filename: test_transforms.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

import numpy
import pytest

from coordio.defaults import POSITIONER_HEIGHT
from coordio.transforms import positionerToWok, wokToPositioner


# A positioner at the centre of the wok with an untilted hole.
HOLE = dict(
    xBeta=15.0,
    yBeta=0.0,
    la=7.4,
    alphaOffDeg=0.0,
    betaOffDeg=0.0,
    dx=0.0,
    dy=0.0,
    b=numpy.array([0.0, 0.0, POSITIONER_HEIGHT]),
    iHat=numpy.array([1.0, 0.0, 0.0]),
    jHat=numpy.array([0.0, 1.0, 0.0]),
    kHat=numpy.array([0.0, 0.0, 1.0]),
)


@pytest.mark.parametrize("newInvKin", [True, False])
def test_wok_to_positioner_round_trip(newInvKin):
    xWok, yWok, _ = positionerToWok(
        30.0,
        150.0,
        HOLE["xBeta"],
        HOLE["yBeta"],
        HOLE["la"],
        HOLE["alphaOffDeg"],
        HOLE["betaOffDeg"],
        HOLE["dx"],
        HOLE["dy"],
        HOLE["b"],
        HOLE["iHat"],
        HOLE["jHat"],
        HOLE["kHat"],
    )

    alpha, beta = wokToPositioner(
        xWok,
        yWok,
        HOLE["xBeta"],
        HOLE["yBeta"],
        HOLE["la"],
        HOLE["alphaOffDeg"],
        HOLE["betaOffDeg"],
        HOLE["dx"],
        HOLE["dy"],
        HOLE["b"],
        HOLE["iHat"],
        HOLE["jHat"],
        HOLE["kHat"],
        newInvKin=newInvKin,
    )

    numpy.testing.assert_allclose([alpha, beta], [30.0, 150.0], atol=1e-6)
