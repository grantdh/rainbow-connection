"""The thin-film reference against closed forms that follow from the Airy formula, and against the formula's own numbers
where nothing cancels: a general phase, a first medium that is not air, an absorbing substrate."""
import pytest

from muppet.reference.film import reflectance

REL = 1e-9


def test_no_film_is_the_bare_substrate():
    # |(1 - 3.9) / (1 + 3.9)|^2
    assert reflectance(1.0, 1.46, 3.9, 0.0, 550.0) == pytest.approx(0.3502707205331112, rel=REL)


def test_a_quarter_wave_film_gives_the_closed_form():
    # ((n0 n2 - n1^2) / (n0 n2 + n1^2))^2 at lam = 4 n1 d
    assert reflectance(1.0, 1.46, 3.9, 100.0, 584.0) == pytest.approx(0.08595990906543313, rel=REL)


def test_a_half_wave_film_is_not_seen():
    assert reflectance(1.0, 1.46, 3.9, 200.0, 584.0) == pytest.approx(0.3502707205331112, rel=REL)


def test_an_absorbing_film_damps_the_fringe():
    # k > 0 with exp(-i omega t). The other sign of k would give 1.1006584510370596.
    assert reflectance(1.0, 1.46 + 0.1j, 3.9, 400.0, 584.0) == pytest.approx(0.13524979762850414, rel=REL)


# The four tests above sit in air and where exp(2i beta) is real: 2 Re(beta) = 0, pi, 2 pi, 4 pi. The next ones do not.
# Their numbers are the Airy formula's. The film's characteristic matrix, a second way to the same R, gives them to 1e-13.


def test_an_absorbing_film_at_a_general_phase():
    # 2 Re(beta) = 1.752 pi: the real and the imaginary part of exp(2i beta) both count
    assert reflectance(1.0, 1.46 + 0.1j, 3.9, 150.0, 500.0) == pytest.approx(0.17995787726111434, rel=REL)


def test_only_the_ratio_of_thickness_to_wavelength_counts():
    # the film of the test before, in micrometres
    assert reflectance(1.0, 1.46 + 0.1j, 3.9, 0.150, 0.500) == pytest.approx(0.17995787726111434, rel=REL)


def test_the_first_medium_is_not_air():
    # Water, a film of higher index than both its neighbours, glass: r01 and r12 differ in sign, and 2 beta = 2.4 pi.
    # lam is the vacuum wavelength, so n0 enters through r01 only.
    assert reflectance(1.33, 2.0, 1.5, 150.0, 500.0) == pytest.approx(0.043868970862929624, rel=REL)


def test_the_arguments_keep_their_names():
    assert reflectance(n0=1.33, n1=2.0, n2=1.5, d=150.0, lam=500.0) == pytest.approx(0.043868970862929624, rel=REL)


def test_an_absorbing_substrate_at_a_general_phase():
    # k > 0 in the substrate too. The other sign of its k would give 0.2079950551365178.
    assert reflectance(1.5, 1.46, 3.9 + 0.5j, 150.0, 500.0) == pytest.approx(0.20646461547707473, rel=REL)


def test_a_thick_absorbing_film_hides_the_substrate():
    # exp(2i beta) underflows to zero. What is left is |r01|^2 = |(1 - n1) / (1 + n1)|^2, and no overflow.
    assert reflectance(1.0, 1.46 + 0.1j, 3.9, 1.0e6, 500.0) == pytest.approx(0.03655800448726408, rel=REL)


def test_matched_media_reflect_nothing():
    assert reflectance(1.5, 1.5, 1.5, 100.0, 500.0) == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize("arguments", [(1.0, 1.46 + 0.1j, 3.9, 400.0, 584.0), (1.0, 1.46, 3.9, 100.0, 584.0),
                                       (1, 2, 3, 0, 500), (1, 2, 3, 100, 500), (1.5, 1.5, 1.5, 100.0, 500.0)])
def test_the_result_is_a_float(arguments):
    assert type(reflectance(*arguments)) is float
