"""Local Streamlit dashboard (127.0.0.1, SQLite WAL read-only views, zero API keys)."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.express as px
import streamlit as st

from src.core.config import load_config
from src.dashboard.queries import DashboardDataProvider, build_signal_chart
from src.data.cache import OHLCVCache
from src.storage.database import Database


def _fmt_ts(ts_sec: int | float | None, tz_name: str) -> str:
    if ts_sec is None or pd.isna(ts_sec):
        return "-"
    return (
        datetime.fromtimestamp(int(ts_sec), tz=UTC)
        .astimezone(ZoneInfo(tz_name))
        .strftime("%Y-%m-%d %H:%M:%S")
    )


def main() -> None:
    st.set_page_config(
        page_title="TradingOtonomCrypto Desk",
        layout="wide",
    )

    cfg_path = os.environ.get("BOT_CONFIG_PATH", "config.yaml")
    try:
        config = load_config(cfg_path, env_path=None)
    except Exception as exc:
        st.error(f"Gagal memuat konfigurasi '{cfg_path}': {exc}")
        return

    db = Database(config.paths.db_path)
    db.init_db()
    cache = OHLCVCache(config.paths.data_dir)
    provider = DashboardDataProvider(db, cache, config)

    st.sidebar.title("TradingOtonomCrypto")
    overview_header = provider.get_overview_metrics()
    st.sidebar.caption(
        f"Exchange: {overview_header['exchange_id']} | Mode: {overview_header['mode']} "
        f"| Status: {overview_header['status']}"
    )

    page = st.sidebar.radio(
        "Halaman",
        [
            "Ringkasan",
            "Forward Test (v3)",
            "Kontrol & Semi",
            "Watchlist",
            "Sinyal",
            "Posisi Terbuka",
            "Riwayat Trade",
            "Performa Sinyal",
            "Notifikasi",
            "Log & Error",
        ],
    )

    if st.sidebar.button("Muat Ulang Data"):
        st.rerun()

    st.sidebar.caption("Dashboard lokal mengirim perintah lewat SQLite commands (tanpa API key).")

    if page == "Ringkasan":
        _render_overview(provider, config.timezone)
    elif page == "Forward Test (v3)":
        _render_forward_report(provider, config.timezone)
    elif page == "Kontrol & Semi":
        _render_control_and_semi(provider, config.timezone)
    elif page == "Watchlist":
        _render_watchlist(provider, config.timezone)
    elif page == "Sinyal":
        _render_signals(provider, config.timezone)
    elif page == "Posisi Terbuka":
        _render_positions(provider, config.timezone)
    elif page == "Riwayat Trade":
        _render_trades(provider, config.timezone)
    elif page == "Performa Sinyal":
        _render_performance(provider)
    elif page == "Notifikasi":
        _render_notifications(provider, config.timezone)
    elif page == "Log & Error":
        _render_logs(provider, config.timezone)


def _render_overview(provider: DashboardDataProvider, tz_name: str) -> None:
    st.header("Ringkasan Status Bot")
    m = provider.get_overview_metrics()

    if m["stop_file_present"] or m["status"] in {"STOPPED", "HALTED"}:
        extra = f" | Alasan: {m['halt_reason']}" if m.get("halt_reason") else ""
        st.warning(f"Status Bot: {m['status']} (STOP file aktif: {m['stop_file_present']}{extra})")

    if m.get("pending_signals_count", 0) > 0:
        st.info(
            f"Ada {m['pending_signals_count']} sinyal SEMI menunggu konfirmasi Beli/Abaikan "
            "di halaman Kontrol & Semi."
        )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Status / Mode", f"{m['status']} ({m['mode']})")
    c2.metric("Equity", f"{m['equity']:.2f} USDT")
    c3.metric("PnL Hari Ini", f"{m['pnl_today']:+.2f} USDT")
    c4.metric("Drawdown", f"{m['drawdown_pct']:.2f}%")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Posisi Terbuka", str(m["open_positions_count"]))
    c6.metric("Total Sinyal", str(m["total_signals"]))
    c7.metric("Notifikasi Belum Dibaca", str(m["unread_notifications"]))
    c8.metric("Gap / Sleep Tercatat", str(m.get("downtime_gaps_count", 0)))

    active_strats = m.get("strategies_active") or []
    st.caption(
        f"Strategi aktif: {', '.join(active_strats) if active_strats else '-'} | "
        f"Scan terakhir: {_fmt_ts(m['last_scan_ts'], tz_name)}"
    )

    eq_df = provider.get_equity_curve_df()
    if len(eq_df) == 0:
        st.info("Kurva equity masih kosong (terisi saat mode paper/live berjalan).")
    else:
        eq_df["waktu"] = eq_df["ts"].apply(lambda t: _fmt_ts(t, tz_name))
        fig = px.line(eq_df, x="waktu", y="equity", title="Kurva Equity")
        st.plotly_chart(fig, use_container_width=True)


def _render_control_and_semi(provider: DashboardDataProvider, tz_name: str) -> None:
    st.header("Kontrol Bot & Konfirmasi Sinyal Semi")
    m = provider.get_overview_metrics()

    c1, c2, c3 = st.columns(3)
    c1.metric("Status Saat Ini", m["status"])
    c2.metric("Mode Aktif", m["mode"])
    c3.metric("Sinyal Pending", str(m.get("pending_signals_count", 0)))

    if m.get("halt_reason"):
        st.error(f"Alasan Halt Terakhir: {m['halt_reason']}")
    if m.get("last_unmonitored_gap"):
        st.warning(f"Catatan Gap / Sleep Terakhir: {m['last_unmonitored_gap']}")

    st.subheader("Kill Switch & Pemulihan")
    col_stop, col_resume = st.columns(2)
    if col_stop.button("STOP (Aktifkan Kill Switch)", type="primary"):
        cmd_id = provider.enqueue_stop()
        st.success(f"Perintah STOP dikirim ke antrian (#{cmd_id}).")
        st.rerun()
    if col_resume.button("RESUME (Lanjutkan Bot)"):
        cmd_id = provider.enqueue_resume()
        st.success(f"Perintah RESUME dikirim ke antrian (#{cmd_id}).")
        st.rerun()

    st.subheader("Ubah Mode Aman (Non-Live)")
    col_mode, col_apply = st.columns([3, 1])
    safe_modes = ["signal", "paper", "semi"]
    default_idx = safe_modes.index(m["mode"]) if m["mode"] in safe_modes else 0
    chosen_mode = col_mode.selectbox(
        "Pilih mode operasi (aktivasi live hanya diizinkan lewat CLI)",
        safe_modes,
        index=default_idx,
    )
    if col_apply.button("Terapkan Mode"):
        cmd_id = provider.enqueue_set_mode(chosen_mode)
        st.success(f"Perintah SET_MODE={chosen_mode} dikirim (#{cmd_id}).")
        st.rerun()

    st.subheader("Sinyal Pending Mode Semi (Kedaluwarsa 5 Menit / Batal jika Harga Geser > 1%)")
    pend_df = provider.get_pending_signals_df()
    if len(pend_df) == 0:
        st.info("Tidak ada sinyal pending saat ini.")
    else:
        for _, row in pend_df.iterrows():
            sig_id = int(row["id"])
            rem = int(row["remaining_sec"])
            mins, secs = divmod(rem, 60)
            st.markdown(
                f"**#{sig_id} {row['symbol']}** | Waktu: `{_fmt_ts(row['ts'], tz_name)}` | "
                f"Entry: `{row['entry']:.6g}` | SL: `{row['stop']:.6g}` | "
                f"TP1: `{row['tp1']:.6g}` | R:R: `{row['rr']:.2f}` | "
                f"Sisa waktu: `{mins}m {secs:02d}s`"
            )
            b_buy, b_ign = st.columns(2)
            if b_buy.button(f"Beli #{sig_id} ({row['symbol']})", key=f"buy_{sig_id}"):
                provider.enqueue_buy(sig_id)
                st.success(f"Perintah BUY untuk #{sig_id} masuk antrian.")
                st.rerun()
            if b_ign.button(f"Abaikan #{sig_id} ({row['symbol']})", key=f"ign_{sig_id}"):
                provider.enqueue_ignore(sig_id)
                st.info(f"Perintah IGNORE untuk #{sig_id} masuk antrian.")
                st.rerun()

    st.subheader("Riwayat Antrian Commands")
    cmd_df = provider.get_recent_commands_df()
    if len(cmd_df) == 0:
        st.info("Belum ada riwayat command.")
    else:
        cmd_df["waktu"] = cmd_df["ts"].apply(lambda t: _fmt_ts(t, tz_name))
        st.dataframe(
            cmd_df[["id", "waktu", "command", "args", "status"]],
            use_container_width=True,
            hide_index=True,
        )


def _render_watchlist(provider: DashboardDataProvider, tz_name: str) -> None:
    st.header("Watchlist Aktif & Riwayat Transisi")
    wl_df = provider.get_watchlist_df()
    if len(wl_df) == 0:
        st.info("Watchlist kosong. Jalankan `python main.py scan` untuk memindai pasar.")
    else:
        st.dataframe(wl_df, use_container_width=True, hide_index=True)

    st.subheader("Event Masuk / Keluar Watchlist")
    ev_df = provider.get_watchlist_events_df()
    if len(ev_df) == 0:
        st.info("Belum ada riwayat event watchlist.")
    else:
        ev_df["waktu"] = ev_df["ts"].apply(lambda t: _fmt_ts(t, tz_name))
        st.dataframe(
            ev_df[["waktu", "symbol", "event", "score", "reason"]],
            use_container_width=True,
            hide_index=True,
        )


def _render_signals(provider: DashboardDataProvider, tz_name: str) -> None:
    st.header("Daftar Sinyal & Grafik Setup")
    strat_ids = provider.get_strategy_ids()
    filter_opts = ["Semua Strategi", *strat_ids]
    chosen = st.selectbox("Filter Strategi", filter_opts, key="signals_strategy_filter")
    strat_filter = None if chosen == "Semua Strategi" else chosen

    sig_df = provider.get_signals_df(strategy_id=strat_filter)
    if len(sig_df) == 0:
        st.info("Belum ada sinyal tersimpan pada filter ini. Jalankan mode `signal` untuk mulai.")
        return

    display_df = sig_df.copy()
    display_df["waktu"] = display_df["ts"].apply(lambda t: _fmt_ts(t, tz_name))
    cols = [
        c
        for c in (
            "id",
            "waktu",
            "strategy_id",
            "frozen_config_hash",
            "symbol",
            "entry",
            "stop",
            "tp1",
            "rr",
            "size",
            "status",
            "mode",
        )
        if c in display_df.columns
    ]
    st.dataframe(display_df[cols], use_container_width=True, hide_index=True)

    options = [
        f"#{row['id']} | [{row.get('strategy_id', 'three_phase')}] {row['symbol']} | "
        f"{_fmt_ts(row['ts'], tz_name)} ({row['status']})"
        for _, row in sig_df.iterrows()
    ]
    selected_idx = st.selectbox(
        "Pilih Sinyal untuk Detail & Grafik",
        range(len(options)),
        format_func=lambda idx: options[idx],
    )
    selected_row = sig_df.iloc[selected_idx].to_dict()
    sel_strat = str(selected_row.get("strategy_id") or "")
    sel_hash = str(selected_row.get("frozen_config_hash") or "-")
    st.caption(f"Strategi: `{sel_strat or 'three_phase'}` | Frozen Config Hash: `{sel_hash}`")

    sig_reason = selected_row.get("reason")
    sig_tf = sig_reason.get("timeframe") if isinstance(sig_reason, dict) else None
    ohlcv = provider.get_signal_ohlcv(
        str(selected_row["symbol"]),
        timeframe=str(sig_tf) if sig_tf else None,
        strategy_id=sel_strat or None,
    )
    fig = build_signal_chart(ohlcv, selected_row)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Detail Alasan Terstruktur")
    st.json(selected_row.get("reason") or {})

    llm_note = provider.get_llm_decision_for_signal(int(selected_row["id"]))
    if llm_note is not None:
        st.subheader("Catatan LLM Advisor")
        st.json(
            {
                "provider": llm_note.get("provider"),
                "model": llm_note.get("model"),
                "decision": llm_note.get("decision"),
                "confidence": llm_note.get("confidence"),
                "risk_score": llm_note.get("risk_score"),
                "reasons": llm_note.get("reasons"),
                "latency_ms": llm_note.get("latency_ms"),
                "cost_usd": llm_note.get("cost_usd"),
                "status": llm_note.get("status"),
            }
        )


def _render_positions(provider: DashboardDataProvider, tz_name: str) -> None:
    st.header("Posisi Terbuka")
    pos_df = provider.get_open_positions_df()
    if len(pos_df) == 0:
        st.info("Tidak ada posisi terbuka saat ini.")
        return
    pos_df["opened"] = pos_df["opened_ts"].apply(lambda t: _fmt_ts(t, tz_name))
    st.dataframe(pos_df, use_container_width=True, hide_index=True)


def _render_trades(provider: DashboardDataProvider, tz_name: str) -> None:
    st.header("Riwayat Trade Tertutup")
    tr_df = provider.get_trades_df()
    if len(tr_df) == 0:
        st.info("Belum ada riwayat trade tertutup.")
        return
    tr_df["closed"] = tr_df["closed_ts"].apply(lambda t: _fmt_ts(t, tz_name))
    st.dataframe(tr_df, use_container_width=True, hide_index=True)


def _render_performance(provider: DashboardDataProvider) -> None:
    st.header("Performa & Validasi Sinyal")
    strat_ids = provider.get_strategy_ids()
    filter_opts = ["Semua Strategi", *strat_ids]
    chosen = st.selectbox("Filter Strategi", filter_opts, key="perf_strategy_filter")
    strat_filter = None if chosen == "Semua Strategi" else chosen

    m = provider.get_signal_performance(strategy_id=strat_filter)

    if m["total_signals"] == 0:
        st.info("Belum ada sinyal untuk dievaluasi pada filter ini.")
        return

    if m["sample_warning"]:
        st.warning(
            f"Sampel masih {m['total_signals']} sinyal (< 50): "
            "hasil belum signifikan secara statistik."
        )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Sinyal", str(m["total_signals"]))
    c2.metric("Win Rate (TP1 vs SL)", f"{m['win_rate_pct']:.2f}%")
    c3.metric("Expectancy Bersih", f"{m['expectancy_pct']:+.3f}% ({m['expectancy_r']:+.2f} R)")
    pf_str = "inf" if m["profit_factor"] == float("inf") else f"{m['profit_factor']:.2f}"
    c4.metric("Profit Factor", pf_str)

    st.subheader("Performa per Horizon")
    horizon_rows = [{"horizon": f"+{h}", **stats} for h, stats in m["by_horizon"].items()]
    st.dataframe(pd.DataFrame(horizon_rows), use_container_width=True, hide_index=True)

    st.subheader("Distribusi MFE & MAE (%)")
    dist_df = pd.DataFrame(
        [
            {"metrik": "MFE", **m["mfe_dist"]},
            {"metrik": "MAE", **m["mae_dist"]},
        ]
    )
    st.dataframe(dist_df, use_container_width=True, hide_index=True)

    llm_df = provider.get_llm_decisions_df(limit=100)
    if len(llm_df) > 0:
        st.subheader("Audit Keputusan LLM Terbaru")
        cols = [
            "symbol",
            "role",
            "provider",
            "model",
            "decision",
            "risk_score",
            "confidence",
            "latency_ms",
            "cost_usd",
            "status",
        ]
        st.dataframe(llm_df[cols], use_container_width=True, hide_index=True)


def _render_notifications(provider: DashboardDataProvider, tz_name: str) -> None:
    st.header("Kotak Masuk Notifikasi")
    col_filter, col_btn = st.columns([3, 1])
    unread_only = col_filter.checkbox("Tampilkan hanya yang belum dibaca", value=True)
    if col_btn.button("Tandai Semua Dibaca"):
        provider.mark_all_notifications_read()
        st.rerun()

    notif_df = provider.get_notifications_df(unread_only=unread_only)
    if len(notif_df) == 0:
        st.info("Tidak ada notifikasi pada filter ini.")
        return

    for _, row in notif_df.iterrows():
        status_label = "BARU" if int(row["read"]) == 0 else "dibaca"
        with st.expander(f"[{status_label}] {_fmt_ts(row['ts'], tz_name)} | {row['title']}"):
            st.text(str(row["body"]))
            if int(row["read"]) == 0 and st.button(
                "Tandai Dibaca", key=f"mark_read_{int(row['id'])}"
            ):
                provider.mark_notification_read(int(row["id"]))
                st.rerun()


def _render_logs(provider: DashboardDataProvider, tz_name: str) -> None:
    st.header("Log Sistem, Gap Sleep, & Daftar Error")

    st.subheader("Riwayat Gap / Sleep Tidak Terpantau (downtime_gaps)")
    gaps_df = provider.get_downtime_gaps_df()
    if len(gaps_df) == 0:
        st.info("Belum ada catatan gap/sleep laptop.")
    else:
        gaps_view = gaps_df.copy()
        gaps_view["mulai"] = gaps_view["prev_ts"].apply(lambda t: _fmt_ts(t, tz_name))
        gaps_view["terdeteksi"] = gaps_view["detected_ts"].apply(lambda t: _fmt_ts(t, tz_name))
        gaps_view["durasi_menit"] = (gaps_view["gap_sec"] / 60.0).round(1)
        st.dataframe(
            gaps_view[["id", "mulai", "terdeteksi", "durasi_menit", "mode", "note"]],
            use_container_width=True,
            hide_index=True,
        )

    err_df = provider.get_errors_df()
    st.subheader("Tabel Errors (SQLite)")
    if len(err_df) == 0:
        st.info("Tidak ada catatan error di database.")
    else:
        err_df["waktu"] = err_df["ts"].apply(lambda t: _fmt_ts(t, tz_name))
        st.dataframe(
            err_df[["waktu", "module", "message"]],
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Tail logs/bot.log")
    log_text = provider.read_recent_logs(lines=100)
    if not log_text:
        st.info("File logs/bot.log belum tersedia.")
    else:
        st.code(log_text, language="text")


def _render_forward_report(provider: DashboardDataProvider, tz_name: str) -> None:
    st.header("Laporan Forward Test Evidence-First (Master Prompt v3)")
    report = provider.get_forward_report(resamples=10_000)

    n_variants = int(report["total_historical_variants_tested"])
    st.info(
        f"Batas mulai forward: `{report.get('frozen_at_utc') or '-'}` | "
        f"Bootstrap: `{report['bootstrap_resamples']:,}` resampel | "
        f"Varian historis diuji: **{n_variants}** "
        "(peringatan multiple testing & data mining aktif)."
    )

    strategies: dict[str, dict] = report.get("strategies") or {}
    if not strategies:
        st.info("Belum ada strategi terdaftar untuk evaluasi forward.")
        return

    summary_rows = []
    for sid, item in strategies.items():
        pf_val = item["profit_factor"]
        pf_str = "inf" if pf_val == float("inf") else f"{pf_val:.3f}"
        br = item["bootstrap_r"]
        summary_rows.append(
            {
                "strategi": sid,
                "sinyal_forward": item["total_forward_signals"],
                "trade_selesai": f"{item['resolved_trades']}/{item['minimum_required']}",
                "expectancy_r": item["expectancy_r"],
                "expectancy_pct": item["expectancy_pct"],
                "profit_factor": pf_str,
                "max_dd_pct": item["max_drawdown_pct"],
                "p_exp_pos_pct": round(br["prob_positive"] * 100.0, 1),
                "ci80_low_r": br["ci80_low"],
                "jendela_positif": f"{item['positive_windows']}/{item['total_windows']}",
                "kesimpulan": item["verdict"],
            }
        )
    st.subheader("Ringkasan Keputusan Per Strategi")
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    selected_sid = st.selectbox(
        "Detail Statistik Strategi",
        list(strategies.keys()),
        key="forward_report_strategy",
    )
    det = strategies[selected_sid]
    verdict = str(det["verdict"])
    if verdict == "LOLOS KE PAPER":
        st.success(f"Kesimpulan [{selected_sid}]: {verdict} | {det['recommendation']}")
    elif verdict == "TIDAK LOLOS":
        st.error(f"Kesimpulan [{selected_sid}]: {verdict} | {det['recommendation']}")
    else:
        st.warning(f"Kesimpulan [{selected_sid}]: {verdict} | {det['recommendation']}")

    if det["suspicious_flag"]:
        st.error(
            "PERINGATAN HASIL MENCURIGAKAN (Bagian 2): "
            + "; ".join(det["suspicious_reasons"])
            + ". Wajib audit look-ahead, recursive, dan data leakage!"
        )

    if det["failed_criteria"]:
        st.subheader("Kriteria Bagian 1 yang Belum Terpenuhi")
        for fc in det["failed_criteria"]:
            st.markdown(f"- {fc}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Trade Selesai", f"{det['resolved_trades']}/{det['minimum_required']}")
    c2.metric("Expectancy Bersih", f"{det['expectancy_r']:+.4f} R ({det['expectancy_pct']:+.2f}%)")
    pf_val = det["profit_factor"]
    c3.metric("Profit Factor", "inf" if pf_val == float("inf") else f"{pf_val:.3f}")
    c4.metric("Max Drawdown", f"{det['max_drawdown_pct']:.2f}%")

    br = det["bootstrap_r"]
    ex3 = det["ex_top3"]
    c5, c6, c7, c8 = st.columns(4)
    c5.metric("P(Expectancy > 0)", f"{br['prob_positive'] * 100:.1f}%")
    c6.metric("CI 80% Bawah (R)", f"{br['ci80_low']:+.4f} R")
    c7.metric("Profit Tanpa Top-3", f"{ex3['profit_ex_top3_usdt']:+.2f} USDT")
    c8.metric("Hit Rate (Info Saja)", f"{det['hit_rate_pct']:.1f}%")

    eq_pts = det.get("equity_curve") or []
    if len(eq_pts) >= 2:
        eq_df = pd.DataFrame(eq_pts)
        eq_df["waktu"] = eq_df["ts"].apply(lambda t: _fmt_ts(t, tz_name))
        fig_eq = px.line(
            eq_df, x="waktu", y="equity", title=f"Simulasi Kurva Ekuitas Forward ({selected_sid})"
        )
        st.plotly_chart(fig_eq, use_container_width=True)

    if det["time_windows"]:
        st.subheader("Konsistensi 4 Jendela Waktu")
        st.dataframe(pd.DataFrame(det["time_windows"]), use_container_width=True, hide_index=True)

    col_coin, col_reg = st.columns(2)
    with col_coin:
        st.subheader("Per Koin")
        if det["per_coin"]:
            st.dataframe(pd.DataFrame(det["per_coin"]), use_container_width=True, hide_index=True)
        else:
            st.info("Belum ada trade per koin.")
    with col_reg:
        st.subheader("Per Rezim BTC")
        if det["per_btc_regime"]:
            st.dataframe(
                pd.DataFrame(det["per_btc_regime"]), use_container_width=True, hide_index=True
            )
        else:
            st.info("Belum ada trade per rezim BTC.")

    cst = det["costs"]
    mt = det["multiple_testing"]
    st.caption(
        f"Biaya PP: {cst['roundtrip_cost_pct']:.2f}% | "
        f"Fee simulasi: {cst['total_fee_usdt']:.4f} USDT | "
        f"Slippage: {cst['total_slippage_usdt']:.4f} USDT | "
        f"Biaya API LLM aktual: ${cst['llm_api_cost_usd']:.6f} ({cst['llm_calls']} call) | "
        f"Deflated Sharpe Prob (N={int(mt['variants_tested'])}): {mt['dsr_prob'] * 100:.1f}%"
    )


if __name__ == "__main__":
    main()
