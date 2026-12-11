"""Compact read-only Streamlit view for Blockmetric liquidation buckets.

No network requests or credential access; accepts validated adapter output.
"""
import streamlit as st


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
    st.metric(label, f"${candidate['price']:,.0f}",
              delta=f"{candidate['distance_pct']:+.2f}% vs source price",
              delta_color="off")
    st.caption(f"Tracked bucket: {_money(candidate['usd'])}")


def render_liquidation_zones(zones, ticker):
    st.markdown("**Liquidation zones · Blockmetric tracked positions**")
    ticker = str(ticker).upper()
    if not zones.get("valid"):
        st.info("Current liquidation bucket data unavailable: " + zones.get("reason", "Unknown issue"))
    else:
        st.caption("Nearest significant buckets within 15% of the provider's BTC/ETH mark; "
                   "at least $1M and 10% of the strongest bucket on that side. "
                   "These are display filters, not confidence levels.")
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
                        st.caption(f"${level['price']:,.0f} · {level['distance_pct']:+.2f}% · {_money(level['usd'])} tracked")
                else:
                    st.caption("None available")
                near = zones.get(f"{side}_near_candidates") or []
                if len(near) > 1:
                    st.caption("Other nearby: " + " | ".join(
                        f"${v['price']:,.0f} ({_money(v['usd'])})" for v in near[1:]))
        st.caption(f"**Source:** Blockmetric · snapshot {zones.get('asof', 'unknown')} · "
                   f"reference ${zones.get('price', 0):,.0f}. "
                   "Tracked DEX positions only; NOT total worldwide liquidation exposure.")

    if ticker == "BTC":
        st.markdown("**Free broader-market reference maps:** "
                    "[Tradeeon](https://www.tradeeon.com/liquidation-heatmap?symbol=BTCUSDT) · "
                    "[TraderMap](https://chart.tradermap.io/en/liquidation-heatmap/btc)")
    elif ticker == "ETH":
        st.markdown("**Free broader-market reference:** "
                    "[Tradeeon](https://www.tradeeon.com/liquidation-heatmap?symbol=ETHUSDT)")
    st.caption("These are estimated or tracked liquidation concentrations—not guaranteed "
               "liquidation events, support/resistance, or price targets. Provider coverage differs.")
