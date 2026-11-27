"""Run-owned field declarations never retain config values or weaken exports."""
from copy import deepcopy
import sys
from pathlib import Path
import pytest
from config_utils import clean_config, new_config_cleaner
from tools.gpu_parity import build_parser, fixture_inputs
sys.path.insert(0, str(Path(__file__).parent/'optimization'))
from test_native_planning import inputs


@pytest.mark.parametrize('strategy', ['ema_anchor', 'trailing_martingale'])
@pytest.mark.parametrize('mode', ['disabled', 'coin', 'position_side', 'portfolio'])
@pytest.mark.parametrize('sides', ['long', 'both'])
def test_run_cleaner_matches_fresh_export(strategy, mode, sides):
    """Canonical exports agree across strategy, activation and HSL layouts."""
    config, *_ = fixture_inputs(build_parser().parse_args([
        '--fixture', strategy, '--sides', sides, '--coins', '1', '--bars', '128', '--hsl', mode]))
    before = deepcopy(config)
    assert new_config_cleaner()(config) == clean_config(config)
    assert config == before


def test_canonical_catalog_is_run_owned_and_results_are_detached(monkeypatch):
    """Reuse declarations only; another run rebuilds them and edits stay visible."""
    config, *_ = fixture_inputs(build_parser().parse_args(['--fixture','ema_anchor','--sides','long','--coins','1','--bars','128']))
    import config.bot_inheritance as inheritance
    original = inheritance.get_side_field_catalog
    calls = []
    def catalog():
        """Build the actual canonical metadata and count its owners."""
        calls.append(1)
        return original()
    monkeypatch.setattr(inheritance, 'get_side_field_catalog', catalog)
    cleaner = new_config_cleaner()
    result = cleaner(config);result['bot']['global']['universe']['approved_coins'].append('TAINT')
    assert cleaner(config) != result
    assert len(calls) == 1
    config['bot']['long']['risk']['max_positions'] = 3
    assert cleaner(config)['bot']['long']['risk']['max_positions'] == 3
    assert len(calls) == 1
    another = new_config_cleaner()
    assert len(calls) == 2 and another(config) == cleaner(config)


@pytest.mark.parametrize('fault', ['retired_schema', 'prepared_source', 'bound_authority'])
def test_run_cleaner_retains_native_rejections(fault):
    """A prior successful export cannot authorize altered source/bound ownership."""
    planner, vector = inputs();config = planner.prepare('candidate', vector).record_config
    cleaner = new_config_cleaner();assert cleaner(config) == clean_config(config)
    if fault == 'retired_schema':config['config_version'] = 'v8.6.0'
    elif fault == 'prepared_source':
        config['bot']['long']['universe']['approved_coins'].source_present = not config['bot']['long']['universe']['approved_coins'].source_present
    else:
        bounds = config['optimize']['bounds'];side = next(iter(bounds));bounds[side]['UNOWNED'] = [0,1]
    with pytest.raises((ValueError, TypeError, KeyError)) as fresh:
        clean_config(config)
    with pytest.raises(type(fresh.value)) as reused:
        cleaner(config)
    assert str(reused.value) == str(fresh.value)


def test_missing_container_defaults_never_alias_retained_catalog():
    """Mutating a schema-filled source list cannot poison the next export."""
    import config.bot_inheritance as inheritance
    config = {'bot': {}}
    cleaner = new_config_cleaner()
    fresh = inheritance.get_side_field_catalog()
    first = cleaner(config)
    assert first['bot']['global']['universe']['approved_coins'] == []
    first['bot']['global']['universe']['approved_coins'].append('TAINT')
    assert cleaner(config) == clean_config(config)
    assert cleaner.__closure__[0].cell_contents == fresh
    config['config_version'] = 'v8.6.0'
    with pytest.raises(ValueError):
        cleaner(config)
    with pytest.raises(ValueError):
        clean_config(config)
    assert cleaner.__closure__[0].cell_contents == fresh
