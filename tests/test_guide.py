import numpy
import pandas
import pytest
from astropy.time import Time
from numpy.testing import assert_allclose, assert_array_almost_equal

from coordio import CoordIOError, Guide, Site, Tangent, calibration, defaults
from coordio.guide import SolvePointing
from coordio.utils import wokxy2radec


numpy.random.seed(0)


CCD_SIZE_MM = defaults.GFA_CHIP_CENTER * 2 * defaults.GFA_PIXEL_SIZE / \
           defaults.MICRONS_PER_MM

nCoords = 100
apoSite = Site("APO")
lcoSite = Site("LCO")

# # set time (not used but required for Observed coords)
apoSite.set_time(2458863, scale='TAI')
lcoSite.set_time(2458863, scale='TAI')


def test_guide_cycle():
    tangX = numpy.random.uniform(
        -CCD_SIZE_MM/2, CCD_SIZE_MM/2, size=nCoords
    )
    tangY = numpy.random.uniform(
        -CCD_SIZE_MM/2, CCD_SIZE_MM/2, size=nCoords
    )
    tangZ = numpy.random.uniform(-0.1, 0.1, size=nCoords)

    tangXYZ = numpy.array([tangX, tangY, tangZ]).T

    for site in [apoSite, lcoSite]:
        for holeID in calibration.VALID_GUIDE_IDS:
            scaleFactor = numpy.random.uniform(.99, 1.01)
            binX = numpy.random.choice([1,2])
            binY = numpy.random.choice([1,2])
            obsAngle = numpy.random.uniform(0,360)
            tc = Tangent(
                tangXYZ, site=site, holeID=holeID,
                scaleFactor=scaleFactor, obsAngle=obsAngle
            )
            gc = Guide(tc, binX=binX, binY=binY)

            _tc = Tangent(
                gc, site=site, holeID=holeID,
                scaleFactor=scaleFactor, obsAngle=obsAngle
            )

            assert_array_almost_equal(tc.xProj, _tc.xProj, decimal=10)
            assert_array_almost_equal(tc.xProj, _tc[:,0], decimal=10)
            assert_array_almost_equal(tc.yProj, _tc.yProj, decimal=10)
            assert_array_almost_equal(tc.yProj, _tc[:,1], decimal=10)
            assert_array_almost_equal(_tc[:,2], numpy.zeros(nCoords), decimal=10)
            assert True not in gc.guide_warn


def test_guide_warn():

    tangX = numpy.random.uniform(-CCD_SIZE_MM/2, CCD_SIZE_MM/2, size=nCoords)
    tangY = numpy.random.uniform(-CCD_SIZE_MM/2, CCD_SIZE_MM/2, size=nCoords)
    tangZ = numpy.random.uniform(-0.1, 0.1, size=nCoords)

    badInds = [2, 3, 4, 5]
    # plug in values that will land outside the chip
    tangX[2] = -5*CCD_SIZE_MM

    tangY[3] = 2*CCD_SIZE_MM

    tangX[4] = CCD_SIZE_MM
    tangY[4] = -CCD_SIZE_MM

    tangY[5] = -5*CCD_SIZE_MM

    tangXYZ = numpy.array([tangX, tangY, tangZ]).T

    for site in [apoSite, lcoSite]:
        for holeID in calibration.VALID_GUIDE_IDS:
            scaleFactor = numpy.random.uniform(.99, 1.01)
            binX = numpy.random.choice([1,2])
            binY = numpy.random.choice([1,2])
            obsAngle = numpy.random.uniform(0,360)
            tc = Tangent(
                tangXYZ, site=site, holeID=holeID,
                scaleFactor=scaleFactor, obsAngle=obsAngle
            )
            gc = Guide(tc, xBin=binX, yBin=binY)

            for ii, warn in enumerate(gc.guide_warn):
                if ii in badInds:
                    assert warn == True
                else:
                    assert warn == False


@pytest.mark.xfail(reason="GFAs not yet handled.")
def test_guide_fail():
    wl = defaults.INST_TO_WAVE["Boss"]

    tangX = numpy.random.uniform(0, CCD_SIZE_MM, size=nCoords)
    tangY = numpy.random.uniform(0, CCD_SIZE_MM, size=nCoords)
    tangZ = numpy.random.uniform(-0.1, 0.1, size=nCoords)
    tangXYZ = numpy.array([tangX, tangY, tangZ]).T

    tc = Tangent(
        tangXYZ, site=apoSite, holeID="GFA-S1", wavelength=wl
    )

    with pytest.raises(CoordIOError) as ee:
        # bad wavelength supplied
        Guide(tc)
    assert "non-guide wavelength" in str(ee)

    tc = Tangent(
        tangXYZ, site=apoSite, holeID="R0C1", wavelength=wl
    )

    with pytest.raises(CoordIOError) as ee:
        # bad hole supplied
        Guide(tc)
    assert "wok hole" in str(ee)

    gx = numpy.random.uniform(50, 80, size=nCoords)
    gy = numpy.random.uniform(50, 80, size=nCoords)
    gxy = numpy.array([gx,gy]).T

    gc = Guide(gxy)

    with pytest.raises(CoordIOError) as ee:
        Tangent(gc, site=apoSite, holeID="R0C1")
    assert "non-GFA location" in str(ee)

    with pytest.raises(CoordIOError) as ee:
        Tangent(gc, site=apoSite, holeID="GFA-S1", wavelength=wl)
    assert "non-guide wavelength" in str(ee)


N_STARS = 20
FIELD = (325.0, 0.0, 10.0)  # High in the sky at both sites at the time used below
OFFSET_PIX = 10


def _simulate_pointing(observatory):
    """Returns a `.SolvePointing` at the true pointing, with centroids and sources."""

    if observatory not in calibration.gfaCoords.index.get_level_values(0):
        pytest.skip(f"No GFA calibrations for {observatory}.")

    rng = numpy.random.default_rng(42)

    sp = SolvePointing(*FIELD)
    header = {
        "DATE-OBS": "2020-09-01 05:00:00",
        "EXPTIMEN": 15.0,
        "IPA": 0.0,
        "ALT": 70.0,
        "AZ": 100.0,
    }
    sp.initializeField(observatory, 1, header)
    sp.skyDistThresh = 3

    centroids = []
    gaia = []
    for gfaNum in range(1, 7):
        # Separate the stars so that they are not within the matching distance.
        grid = numpy.stack(numpy.meshgrid(range(5), range(4)), -1).reshape(-1, 2)
        xy = 250 + grid * 380 + rng.uniform(-50, 50, size=(N_STARS, 2))
        xWok, yWok = sp.pix2wok(xy[:, 0], xy[:, 1], gfaNum)
        ra, dec, _ = wokxy2radec(
            xWok,
            yWok,
            "GFA",
            *FIELD,
            observatory,
            sp.obsTimeRef.jd,
            focalScale=sp.scale,
        )

        centroids.append(
            pandas.DataFrame(
                {
                    "gfaNum": gfaNum,
                    "x": xy[:, 0],
                    "y": xy[:, 1],
                    "flux": 1e4,
                    "gain": 1.0,
                    "xWokMeas": xWok,
                    "yWokMeas": yWok,
                    "raMeas": ra,
                    "decMeas": dec,
                }
            )
        )
        gaia.append(
            pandas.DataFrame(
                {
                    "gfaNum": gfaNum,
                    "source_id": gfaNum * 1000 + numpy.arange(N_STARS),
                    "ra": ra,
                    "dec": dec,
                    "pmra": 0.0,
                    "pmdec": 0.0,
                    "parallax": 0.1,
                    "phot_g_mean_mag": 14.0,
                    "bp_rp": 1.0,
                }
            )
        )

    sp.allCentroids = pandas.concat(centroids, ignore_index=True)
    sp.allGaia = pandas.concat(gaia)

    return sp


def _add_neighbours(sp, gfaNum=6, n=3):
    """Adds centroids without a Gaia source close to ``n`` stars of a camera.

    The new centroids go first, so that the order does not favour the good ones.
    """

    cents = sp.allCentroids
    extra = cents[cents.gfaNum == gfaNum].head(n).copy()
    extra["x"] += OFFSET_PIX
    xWok, yWok = sp.pix2wok(extra.x.to_numpy(), extra.y.to_numpy(), gfaNum)
    extra["xWokMeas"] = xWok
    extra["yWokMeas"] = yWok
    extra["decMeas"] += 2 / 3600

    return pandas.concat([extra, cents], ignore_index=True)


@pytest.mark.parametrize("observatory", ["APO", "LCO"])
@pytest.mark.parametrize("method", ["_matchWCS", "_matchWok"])
def test_solve_pointing_unique_matches(observatory, method):
    sp = _simulate_pointing(observatory)
    original = sp.allCentroids.copy()
    sp.allCentroids = _add_neighbours(sp)

    getattr(sp, method)()

    matched = sp.matchedSources
    assert matched.source_id.is_unique
    assert len(matched) == 6 * N_STARS

    # The centroids kept are those of the real stars, in the same order.
    assert_allclose(matched.x, original.x)
    assert_allclose(matched.y, original.y)


@pytest.mark.parametrize("observatory", ["APO", "LCO"])
def test_solve_pointing_resolve_with_neighbours(observatory):
    sp = _simulate_pointing(observatory)
    cents = _add_neighbours(sp)[["gfaNum", "x", "y", "flux", "gain"]]

    fit = sp.reSolve(2, Time(sp.obsTimeRef), sp.exptime, cents)

    # Less than 0.01 arcsec for all the cameras, and no change in the pointing.
    max_rms = 0.01 / 3600 * sp.plate_scale
    assert (fit.fit_rms.rms < max_rms).all()
    assert abs(fit.delta_ra) < 0.01
    assert abs(fit.delta_dec) < 0.01
    assert abs(fit.delta_rot) < 0.1
