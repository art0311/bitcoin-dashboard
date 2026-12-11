"""Read-only BTC liquidation view: Tradeeon embed and Blockmetric tracked levels.

Drop-in replacement for liquidation_zone_view.py. Keeps the public interface
render_liquidation_zones(zones, ticker) unchanged and never accesses secrets or
writes data. The iframe is for visualization only, not a machine-readable API.
"""
import streamlit as st
import streamlit.components.v1 as components


TRADEEON_BTC_EMBED = "https://www.tradeeon.com/embed/liquidation-heatmap/btc"
TRADEEON_BTC_PAGE = "https://www.tradeeon.com/liquidation-heatmap/btc"


def _money(amount):
    if amount is None:
        return "N/A"
    if abs(amount) >= 1e9:
        return f"${amount / 1e9:,.2f}B"
    if abs(amount) >= 1e6:
        return f"${amount / 1e6:,.1f}M"
    return f"${amount:,.0f}"


def _level(label, candidate):
    if candidate is None:
        st.metric(label, "No qualifying nearby cluster")
        return
    st.metric(
        label,
        f"${candidate['price']:,.0f}",
        delta=f"{candidate['distance_pct']:+.2f}% vs source price",
        delta_color="off",
    )
    st.caption(f"Tracked bucket: {_money(candidate['usd'])}")


def _render_blockmetric(zones, ticker):
    st.markdown("**Blockmetric · tracked-position liquidation levels**")
    if not zones.get("valid"):
        st.info("Current liquidation bucket data unavailable: " +
                str(zones.get("reason") or "Unknown issue"))
        return

    st.caption(
        "Nearest significant buckets within 15% of the provider's BTC/ETH mark; "
        "at least $1M and 10% of the strongest bucket on that side. "
        "These are display filters, not confidence levels."
    )
    left, right = st.columns(2)
    with left:
        _level("▼ Nearest significant longs below", zones.get("long_near"))
    with right:
        _level("▲ Nearest significant shorts above", zones.get("short_near"))

    with st.expander("Largest overall clusters & additional nearby levels", expanded=False):
        for side, title in (("long", "Long positions at risk below"),
                            ("short", "Short positions at risk above")):
            st.markdown(f"**{title}**")
            entries = zones.get(f"{side}_top") or []
            if entries:
                for level in entries:
                    st.caption(
                        f"${level['price']:,.0f} · "
                        f"{level['distance_pct']:+.2f}% · "
                        f"{_money(level['usd'])} tracked"
                    )
            else:
                st.caption("None available")
            near = zones.get(f"{side}_near_candidates") or []
            if len(near) > 1:
                st.caption("Other nearby: " + " | ".join(
                    f"${v['price']:,.0f} ({_money(v['usd'])})" for v in near[1:]
                ))

    price = zones.get("price")
    ref = f"${price:,.0f}" if isinstance(price, (float, int)) else "unavailable"
    st.caption(
        f"**Source:** Blockmetric · snapshot {zones.get('asof', 'unknown')} · "
        f"reference {ref}. Tracked DEX positions only, NOT worldwide liquidation exposure."
    )


def render_liquidation_zones(zones, ticker):
    """Render one primary multi-exchange chart plus an independent data tab.

    Existing caller stays exactly: render_liquidation_zones(zones, ASSET_TICKER).
    Neither provider's numbers are merged into the 24h directional score.
    """
    ticker = str(ticker).upper()
    st.markdown("**Liquidation analysis**")

    if ticker == "BTC":
        heatmap, levels = st.tabs(["Tradeeon heatmap", "Blockmetric levels"])
        with heatmap:
            st.caption(
                "Live multi-exchange liquidation heatmap modeled from Binance, "
                "Bybit and OKX open interest. Estimates, not observed "
                "worldwide positions."
            )
            components.iframe(TRADEEON_BTC_EMBED, height=560, scrolling=True)
            # Tradeeon's free embed requests visible attribution below the frame.
            st.caption(
                "Live BTC liquidation heatmap by "
                f"[Tradeeon]({TRADEEON_BTC_PAGE}). "
                "If the embedded chart doesn't load, open the source page."
            )
            st.caption(
                "The visual embed is independent of our Blockmetric figures "
                "and does not supply numbers to the directional score."
            )
        with levels:
            _render_blockmetric(zones, ticker)

    else:
        # Keep the established numeric display for ETH and other supported
        # assets until their exact third-party embed path is verified.
        _render_blockmetric(zones, ticker)
        if ticker == "ETH":
            st.markdown(
                "**Broader-market reference:** "
                "[Tradeeon ETH heatmap]"
                "(https://www.tradeeon.com/liquidation-heatmap?symbol=ETHUSDT)"
            )

    st.caption(
        "Both sources estimate or track liquidation concentrations, not "
        "guaranteed liquidation events, support/resistance or price targets. "
        "Their market coverage and methodology differ."
    )
