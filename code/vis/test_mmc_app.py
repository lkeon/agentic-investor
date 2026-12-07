"""Tests for visualisation click handling and hardening."""

from types import SimpleNamespace

import pandas as pd
import plotly.graph_objects as go

import vis.data as data_module
import vis.mmc_app as mmc_app


def test_clicked_code_accepts_scatter3d_point_number_payload() -> None:
    """Resolve the payload emitted for a Plotly Scatter3d point click."""

    frame = pd.DataFrame(
        {
            "canonical_code": ["MMC-A", "MMC-B"],
            "x": [0.0, 1.0],
            "y": [0.0, 1.0],
            "z": [0.0, 1.0],
        }
    )
    figure = go.Figure(
        go.Scatter3d(
            x=frame["x"],
            y=frame["y"],
            z=frame["z"],
            customdata=frame[["canonical_code"]].to_numpy(),
        )
    )
    events = [
        {
            "x": 1.0,
            "y": 1.0,
            "curveNumber": 0,
            "pointNumber": 1,
        }
    ]

    assert (
        mmc_app._clicked_code(
            events,
            figure,
            frame,
            code_column="canonical_code",
        )
        == "MMC-B"
    )


def test_clicked_code_resolves_a_graph_link_endpoint() -> None:
    """An edge click selects the MMC located at that edge endpoint."""

    frame = pd.DataFrame(
        {
            "canonical_code": ["MMC-A", "MMC-B"],
            "x": [0.0, 1.0],
            "y": [0.0, 1.0],
            "z": [0.0, 1.0],
        }
    )
    figure = go.Figure(
        go.Scatter3d(
            x=[0.0, 1.0, None],
            y=[0.0, 1.0, None],
            z=[0.0, 1.0, None],
            mode="lines",
        )
    )
    events = [
        {
            "curveNumber": 0,
            "pointNumber": 1,
        }
    ]

    assert (
        mmc_app._clicked_code(
            events,
            figure,
            frame,
            code_column="canonical_code",
        )
        == "MMC-B"
    )


def test_replayed_click_is_not_resolved_again() -> None:
    """Ignore a retained component event after trace ordering changes."""

    frame = pd.DataFrame(
        {
            "canonical_code": ["MMC-A", "MMC-B"],
            "x": [0.0, 1.0],
            "y": [0.0, 1.0],
            "z": [0.0, 1.0],
        }
    )
    first_figure = go.Figure(
        go.Scatter3d(
            x=frame["x"],
            y=frame["y"],
            z=frame["z"],
            customdata=[["MMC-A"], ["MMC-B"]],
        )
    )
    reordered_figure = go.Figure(
        go.Scatter3d(
            x=frame["x"],
            y=frame["y"],
            z=frame["z"],
            customdata=[["MMC-B"], ["MMC-A"]],
        )
    )
    events = [
        {
            "x": 1.0,
            "y": 1.0,
            "curveNumber": 0,
            "pointNumber": 1,
        }
    ]
    state: dict[str, str] = {}

    first_events = mmc_app._consume_click_events(
        events,
        state=state,
        state_key="last_click",
    )
    assert (
        mmc_app._clicked_code(
            first_events,
            first_figure,
            frame,
            code_column="canonical_code",
        )
        == "MMC-B"
    )

    replayed_events = mmc_app._consume_click_events(
        events,
        state=state,
        state_key="last_click",
    )
    assert (
        mmc_app._clicked_code(
            replayed_events,
            reordered_figure,
            frame,
            code_column="canonical_code",
        )
        is None
    )


def test_plot_uses_native_webgl_resolution() -> None:
    """Avoid Plotly's expensive two-times WebGL framebuffer."""

    assert mmc_app.PLOTLY_GL_PIXEL_RATIO == 1


def test_projection_caches_are_bounded() -> None:
    """Projection caches should be limited to a single entry each."""

    assert mmc_app._load_mmc_projection._info.max_entries == 1
    assert mmc_app._load_mmf_projection._info.max_entries == 1


def test_supporting_fragment_cache_is_timeboxed_and_unpersisted() -> None:
    """Supporting-fragment caching should be bounded and non-persistent."""

    assert mmc_app._load_supporting_fragments._info.max_entries == 256
    assert mmc_app._load_supporting_fragments._info.ttl == "24h"
    assert mmc_app._load_supporting_fragments._info.persist is False


def test_supporting_fragments_are_not_loaded_when_expander_is_closed(
    monkeypatch,
) -> None:
    """Supporting fragments should stay lazy until the expander is opened."""

    class FakeExpander:
        def __init__(self) -> None:
            self.open = False

        def __enter__(self) -> "FakeExpander":
            return self

        def __exit__(self, exc_type, exc, tb) -> bool:
            return False

    monkeypatch.setattr(mmc_app.st, "expander", lambda *args, **kwargs: FakeExpander())
    monkeypatch.setattr(mmc_app.st, "caption", lambda *args, **kwargs: None)
    monkeypatch.setattr(mmc_app.st, "info", lambda *args, **kwargs: None)

    def fail_loader(*args, **kwargs):
        raise AssertionError("loader should not run")

    monkeypatch.setattr(mmc_app, "_load_supporting_fragments", fail_loader)

    mmc_app._show_supporting_fragments(["FRAG-1"])


def test_render_title_uses_subheader_and_safe_strings(monkeypatch) -> None:
    """Database-derived titles should render through Streamlit subheaders."""

    calls: list[tuple[str, object]] = []

    def fake_subheader(value: object) -> None:
        calls.append(("subheader", value))

    monkeypatch.setattr(mmc_app.st, "subheader", fake_subheader)

    mmc_app._render_title("Alpha <beta>")

    assert calls == [("subheader", "Alpha <beta>")]


def test_data_loading_helpers_are_read_only(monkeypatch) -> None:
    """Database load helpers should not attempt writes through the session."""

    class FakeSession:
        def __init__(self) -> None:
            self.added: list[object] = []
            self.flushed = False
            self.committed = False
            self.rolled_back = False

        def add(self, *args, **kwargs) -> None:
            self.added.append((args, kwargs))

        def flush(self) -> None:
            self.flushed = True

        def commit(self) -> None:
            self.committed = True

        def rollback(self) -> None:
            self.rolled_back = True

        def scalars(self, statement):
            return []

        def execute(self, statement):
            return SimpleNamespace(all=lambda: [])

    class FakeSessionContext:
        def __init__(self, session: FakeSession) -> None:
            self.session = session

        def __enter__(self) -> FakeSession:
            return self.session

        def __exit__(self, exc_type, exc, tb) -> bool:
            return False

    fake_session = FakeSession()
    monkeypatch.setattr(data_module, "SessionLocal", lambda: FakeSessionContext(fake_session))

    data_module.load_graph_data()
    data_module.load_supporting_fragments(["FRAG-1"])
    data_module.load_mmf_network_data()

    assert fake_session.added == []
    assert fake_session.flushed is False
    assert fake_session.committed is False
    assert fake_session.rolled_back is False
