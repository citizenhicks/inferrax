//! Zero-dependency Cyberpunk / Sci-Fi terminal UI & real-time telemetry engine for `inferrax`.
//!
//! Automatically adapts to TTY vs piped streams, detects 24-bit TrueColor vs 256-color
//! terminals, queries terminal dimensions via `ioctl(TIOCGWINSZ)`, and honors `NO_COLOR`,
//! `CLICOLOR=0`, and `CLICOLOR_FORCE=1`. All rich chrome and live dashboards go to `stderr`
//! so machine-readable `stdout` stays completely clean.

use std::collections::VecDeque;
use std::env;
use std::io::{self, IsTerminal, Write};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Color and terminal capability for a target stream.
#[derive(Clone, Copy)]
pub struct Style {
    pub color: bool,
    pub truecolor: bool,
    pub tty: bool,
}

impl Style {
    pub fn stdout() -> Self {
        let tty = io::stdout().is_terminal();
        let color = should_color(tty);
        Self {
            color,
            truecolor: color && detect_truecolor(),
            tty,
        }
    }

    pub fn stderr() -> Self {
        let tty = io::stderr().is_terminal();
        let color = should_color(tty);
        Self {
            color,
            truecolor: color && detect_truecolor(),
            tty,
        }
    }

    pub fn wrap(&self, code: &str, text: &str) -> String {
        if self.color {
            format!("\x1b[{code}m{text}\x1b[0m")
        } else {
            text.to_owned()
        }
    }

    /// TrueColor RGB foreground with automatic 256-color fallback.
    pub fn rgb(&self, r: u8, g: u8, b: u8, fallback_256: u8, bold: bool, text: &str) -> String {
        if !self.color {
            return text.to_owned();
        }
        let b_pfx = if bold { "1;" } else { "" };
        if self.truecolor {
            format!("\x1b[{b_pfx}38;2;{r};{g};{b}m{text}\x1b[0m")
        } else {
            format!("\x1b[{b_pfx}38;5;{fallback_256}m{text}\x1b[0m")
        }
    }

    pub fn bold(&self, s: &str) -> String { self.wrap("1", s) }
    pub fn dim(&self, s: &str) -> String { self.wrap("2", s) }
    pub fn italic(&self, s: &str) -> String { self.wrap("3", s) }

    // Cyberpunk Neon Palette
    pub fn cyan(&self, s: &str) -> String { self.rgb(0, 245, 255, 51, false, s) }
    pub fn cyan_bold(&self, s: &str) -> String { self.rgb(0, 245, 255, 51, true, s) }
    pub fn magenta(&self, s: &str) -> String { self.rgb(255, 42, 133, 199, false, s) }
    pub fn magenta_bold(&self, s: &str) -> String { self.rgb(255, 42, 133, 199, true, s) }
    pub fn indigo(&self, s: &str) -> String { self.rgb(168, 85, 247, 141, false, s) }
    pub fn indigo_bold(&self, s: &str) -> String { self.rgb(168, 85, 247, 141, true, s) }
    pub fn green(&self, s: &str) -> String { self.rgb(0, 255, 156, 48, false, s) }
    pub fn green_bold(&self, s: &str) -> String { self.rgb(0, 255, 156, 48, true, s) }
    pub fn amber(&self, s: &str) -> String { self.rgb(255, 184, 0, 220, false, s) }
    pub fn amber_bold(&self, s: &str) -> String { self.rgb(255, 184, 0, 220, true, s) }
    pub fn red_bold(&self, s: &str) -> String { self.rgb(255, 59, 92, 203, true, s) }
    pub fn muted(&self, s: &str) -> String { self.rgb(138, 155, 180, 245, false, s) }
    pub fn border(&self, s: &str) -> String { self.rgb(52, 82, 110, 240, false, s) }
    pub fn border_glow(&self, s: &str) -> String { self.rgb(0, 175, 215, 38, false, s) }
    pub fn grid(&self, s: &str) -> String { self.rgb(42, 56, 76, 238, false, s) }
    pub fn white_bold(&self, s: &str) -> String { self.rgb(238, 246, 255, 255, true, s) }

    pub fn badge_cyan(&self, s: &str) -> String {
        if !self.color {
            return format!("[{s}]");
        }
        if self.truecolor {
            format!("\x1b[1;38;2;8;14;24;48;2;0;245;255m {s} \x1b[0m")
        } else {
            format!("\x1b[1;38;5;16;48;5;51m {s} \x1b[0m")
        }
    }

    pub fn badge_magenta(&self, s: &str) -> String {
        if !self.color {
            return format!("[{s}]");
        }
        if self.truecolor {
            format!("\x1b[1;38;2;255;255;255;48;2;255;42;133m {s} \x1b[0m")
        } else {
            format!("\x1b[1;38;5;255;48;5;199m {s} \x1b[0m")
        }
    }

    pub fn badge_indigo(&self, s: &str) -> String {
        if !self.color {
            return format!("[{s}]");
        }
        if self.truecolor {
            format!("\x1b[1;38;2;255;255;255;48;2;139;61;255m {s} \x1b[0m")
        } else {
            format!("\x1b[1;38;5;255;48;5;99m {s} \x1b[0m")
        }
    }

    pub fn badge_green(&self, s: &str) -> String {
        if !self.color {
            return format!("[{s}]");
        }
        if self.truecolor {
            format!("\x1b[1;38;2;8;16;14;48;2;0;255;156m {s} \x1b[0m")
        } else {
            format!("\x1b[1;38;5;16;48;5;48m {s} \x1b[0m")
        }
    }

    pub fn badge_amber(&self, s: &str) -> String {
        if !self.color {
            return format!("[{s}]");
        }
        if self.truecolor {
            format!("\x1b[1;38;2;16;12;4;48;2;255;184;0m {s} \x1b[0m")
        } else {
            format!("\x1b[1;38;5;16;48;5;220m {s} \x1b[0m")
        }
    }

    pub fn pill(&self, code: &str, s: &str) -> String {
        if self.color {
            format!("\x1b[{code}m{s}\x1b[0m")
        } else {
            s.to_owned()
        }
    }
}

fn should_color(is_tty: bool) -> bool {
    if env::var_os("NO_COLOR").is_some() {
        return false;
    }
    if let Ok(v) = env::var("CLICOLOR_FORCE") {
        if v != "0" && !v.is_empty() {
            return true;
        }
    }
    if let Ok(v) = env::var("CLICOLOR") {
        if v == "0" {
            return false;
        }
    }
    is_tty && env::var("TERM").map(|t| t != "dumb").unwrap_or(true)
}

fn detect_truecolor() -> bool {
    if let Ok(ct) = env::var("COLORTERM") {
        let lower = ct.to_ascii_lowercase();
        if lower.contains("truecolor") || lower.contains("24bit") {
            return true;
        }
    }
    if let Ok(tp) = env::var("TERM_PROGRAM") {
        let lower = tp.to_ascii_lowercase();
        if lower.contains("ghostty")
            || lower.contains("iterm")
            || lower.contains("wezterm")
            || lower.contains("warp")
            || lower.contains("vscode")
            || lower.contains("kitty")
            || lower.contains("alacritty")
            || lower.contains("rex")
            || lower.contains("rio")
        {
            return true;
        }
    }
    if let Ok(term) = env::var("TERM") {
        if term.contains("direct") || term.contains("ghostty") || term.contains("kitty") {
            return true;
        }
    }
    false
}

/// Query `(cols, rows)` of stderr TTY via macOS `ioctl(TIOCGWINSZ)` without external crates.
pub fn term_size() -> (usize, usize) {
    #[cfg(target_os = "macos")]
    {
        #[repr(C)]
        struct WinSize {
            ws_row: u16,
            ws_col: u16,
            ws_xpixel: u16,
            ws_ypixel: u16,
        }
        const TIOCGWINSZ: u64 = 0x4008_7468;
        unsafe extern "C" {
            fn ioctl(fd: std::ffi::c_int, request: std::ffi::c_ulong, ...) -> std::ffi::c_int;
        }
        let mut ws = WinSize {
            ws_row: 0,
            ws_col: 0,
            ws_xpixel: 0,
            ws_ypixel: 0,
        };
        // Try stderr (2), stdout (1), stdin (0) in order.
        for fd in [2, 1, 0] {
            // SAFETY: `ws` is a valid `WinSize` struct for `TIOCGWINSZ`.
            let rc = unsafe { ioctl(fd, TIOCGWINSZ as std::ffi::c_ulong, &mut ws as *mut WinSize) };
            if rc == 0 && ws.ws_col >= 40 && ws.ws_row >= 12 {
                return (ws.ws_col as usize, ws.ws_row as usize);
            }
        }
    }
    let cols = env::var("COLUMNS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&c| c >= 40)
        .unwrap_or(116);
    let rows = env::var("LINES")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&r| r >= 12)
        .unwrap_or(34);
    (cols, rows)
}

/// Visual character count ignoring ANSI escape sequences.
pub fn visible_len(s: &str) -> usize {
    let mut len = 0usize;
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' && chars.peek() == Some(&'[') {
            chars.next();
            for nc in chars.by_ref() {
                if ('@'..='~').contains(&nc) {
                    break;
                }
            }
        } else {
            len += 1;
        }
    }
    len
}

/// Truncate an ANSI-colored string to at most `max_cols` visible characters,
/// preserving ANSI sequences cleanly and closing with reset when truncated.
pub fn truncate_ansi(s: &str, max_cols: usize) -> String {
    if visible_len(s) <= max_cols {
        return s.to_owned();
    }
    if max_cols == 0 {
        return String::new();
    }
    let mut out = String::with_capacity(s.len());
    let mut vis = 0usize;
    let mut has_ansi = false;
    let mut chars = s.chars().peekable();
    let limit = max_cols.saturating_sub(1);
    while let Some(c) = chars.next() {
        if c == '\x1b' && chars.peek() == Some(&'[') {
            has_ansi = true;
            out.push(c);
            if let Some(br) = chars.next() {
                out.push(br);
            }
            for nc in chars.by_ref() {
                out.push(nc);
                if ('@'..='~').contains(&nc) {
                    break;
                }
            }
        } else {
            if vis >= limit {
                out.push('…');
                break;
            }
            out.push(c);
            vis += 1;
        }
    }
    if has_ansi {
        out.push_str("\x1b[0m");
    }
    out
}

/// Pad or truncate an ANSI string to exact visible width `width`.
pub fn fit_ansi(s: &str, width: usize) -> String {
    let mut t = truncate_ansi(s, width);
    let vis = visible_len(&t);
    if vis < width {
        t.push_str(&" ".repeat(width - vis));
    }
    t
}

/// Cyberpunk tactical HUD panel with exact outer width `outer_w`.
pub fn render_hud_panel(
    st: Style,
    title: &str,
    right_tag: &str,
    lines: &[String],
    outer_w: usize,
) -> Vec<String> {
    let outer_w = outer_w.max(20);
    let inner_w = outer_w.saturating_sub(4); // "┃ " + content + " ┃"
    let mut rows = Vec::with_capacity(lines.len() + 2);

    // Top border: ┏━━◢ TITLE ◣━━━━━━━━[ TAG ]━━┓
    let left_prefix = format!("{} ", st.border_glow("┏━━◢"));
    let title_part = format!("{title} {}", st.border_glow("◣"));
    let right_part = if right_tag.is_empty() {
        st.border_glow("━━┓")
    } else {
        format!(
            "{} {} {}",
            st.border("["),
            right_tag,
            st.border_glow("]━━┓")
        )
    };
    let used = visible_len(&left_prefix) + visible_len(&title_part) + visible_len(&right_part);
    let fill = outer_w.saturating_sub(used);
    let top = format!(
        "{left_prefix}{title_part}{}{right_part}",
        st.border(&"━".repeat(fill))
    );
    rows.push(truncate_ansi(&top, outer_w));

    for line in lines {
        let content = fit_ansi(line, inner_w);
        rows.push(format!(
            "{} {content} {}",
            st.border("┃"),
            st.border("┃")
        ));
    }

    let bot = format!(
        "{}{}{}",
        st.border_glow("┗━"),
        st.border(&"━".repeat(outer_w.saturating_sub(4))),
        st.border_glow("━┛")
    );
    rows.push(bot);
    rows
}

/// Render a Cyberpunk tactical HUD card as a multiline string.
pub fn render_card(st: Style, title: &str, lines: &[String], min_width: usize) -> String {
    let content_w = lines
        .iter()
        .map(|l| visible_len(l))
        .max()
        .unwrap_or(0)
        .max(visible_len(title) + 8)
        .max(min_width);
    let outer_w = content_w + 4;
    let panel = render_hud_panel(st, title, "", lines, outer_w);
    let mut out = String::new();
    for row in panel {
        out.push_str("  ");
        out.push_str(&row);
        out.push('\n');
    }
    out
}

/// Combine two equal-height panel columns side by side with a 1-space gutter.
pub fn join_panels_lr(left: &[String], right: &[String]) -> Vec<String> {
    let n = left.len().max(right.len());
    let lw = left.first().map(|s| visible_len(s)).unwrap_or(0);
    let rw = right.first().map(|s| visible_len(s)).unwrap_or(0);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let l = left
            .get(i)
            .cloned()
            .unwrap_or_else(|| " ".repeat(lw));
        let r = right
            .get(i)
            .cloned()
            .unwrap_or_else(|| " ".repeat(rw));
        out.push(format!("{l} {r}"));
    }
    out
}

// ============================================================================
// High-Resolution Sci-Fi Charts (2x4 Unicode Braille, Sparklines, HUD Gauges)
// ============================================================================

/// Color palette themes for Braille waveform charts.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ChartTheme {
    /// Electric Cyan -> Cyber Violet -> Hot Magenta (throughput / velocity).
    CyberVelocity,
    /// Acid Emerald -> Electric Cyan -> Solar Amber -> Laser Red (memory / load).
    ThermalMem,
    /// Plasma Violet -> Neon Magenta (latency / TTFT).
    PlasmaLatency,
}

/// Color themes for segmented HUD progress bars.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum BarTheme {
    Cyan,
    Emerald,
    Violet,
    /// Automatically shifts Emerald -> Cyan -> Amber -> Magenta/Red as utilization grows.
    Thermal,
}

/// Render a glowing segmented cyberpunk HUD bar (`▰`/`▱`).
pub fn render_hud_bar(st: Style, ratio: f64, width: usize, theme: BarTheme) -> String {
    let width = width.max(4);
    let r = ratio.clamp(0.0, 1.0);
    let filled = ((r * width as f64).round() as usize).min(width);
    let empty = width - filled;
    let fill_str = "▰".repeat(filled);
    let empty_str = "▱".repeat(empty);
    let colored_fill = match theme {
        BarTheme::Cyan => st.cyan_bold(&fill_str),
        BarTheme::Emerald => st.green_bold(&fill_str),
        BarTheme::Violet => st.indigo_bold(&fill_str),
        BarTheme::Thermal => {
            if r >= 0.90 {
                st.red_bold(&fill_str)
            } else if r >= 0.72 {
                st.amber_bold(&fill_str)
            } else if r >= 0.45 {
                st.cyan_bold(&fill_str)
            } else {
                st.green_bold(&fill_str)
            }
        }
    };
    format!("{colored_fill}{}", st.grid(&empty_str))
}

/// Render an 8-level colored Unicode sparkline (`▁▂▃▄▅▆▇█`) from recent samples.
pub fn render_sparkline(st: Style, samples: &[f64], max_cols: usize) -> String {
    const BLOCKS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    if max_cols == 0 {
        return String::new();
    }
    if samples.is_empty() {
        return st.grid(&"·".repeat(max_cols.min(16)));
    }
    let slice = if samples.len() > max_cols {
        &samples[samples.len() - max_cols..]
    } else {
        samples
    };
    let max_v = slice
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(0.0f64, f64::max)
        .max(1e-6);
    let mut out = String::new();
    for &v in slice {
        let norm = if v.is_finite() && v > 0.0 {
            (v / max_v).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let idx = ((norm * 7.0).round() as usize).min(7);
        let ch = BLOCKS[idx].to_string();
        let painted = if norm >= 0.85 {
            st.magenta_bold(&ch)
        } else if norm >= 0.55 {
            st.cyan_bold(&ch)
        } else if norm >= 0.25 {
            st.indigo(&ch)
        } else {
            st.muted(&ch)
        };
        out.push_str(&painted);
    }
    out
}

/// Render a high-resolution 2×4 Unicode Braille waveform chart (`width_cols × height_rows`).
///
/// Each character cell maps 2 horizontal subpixels × 4 vertical subpixels into a Braille
/// glyph (`U+2800..U+28FF`), yielding sharp oscilloscope-style curves with subtle area fill,
/// Y-axis scale readouts, and vertical neon color gradients.
pub fn render_braille_chart(
    st: Style,
    samples: &[f64],
    total_width: usize,
    height_rows: usize,
    theme: ChartTheme,
    unit: &str,
    floor_zero: bool,
) -> Vec<String> {
    let height_rows = height_rows.clamp(2, 12);
    let axis_w = 8usize; // e.g. " 180.0 │"
    let plot_cols = total_width.saturating_sub(axis_w).max(8);
    let sub_w = plot_cols * 2;
    let sub_h = height_rows * 4;

    let finite: Vec<f64> = samples
        .iter()
        .copied()
        .map(|v| if v.is_finite() { v.max(0.0) } else { 0.0 })
        .collect();
    let raw_max = finite.iter().copied().fold(0.0f64, f64::max);
    let raw_min = if floor_zero {
        0.0
    } else {
        finite
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
            .min(raw_max)
    };
    let y_min = if raw_min.is_finite() { raw_min } else { 0.0 };
    let y_max = if raw_max <= y_min + 1e-6 {
        (y_min + 10.0).max(1.0)
    } else {
        raw_max * 1.12
    };
    let span = (y_max - y_min).max(1e-6);

    // Subpixel bitmap: bitmask per (row, col)
    let mut bits = vec![vec![0u8; plot_cols]; height_rows];
    // Track which cells are on the main curve vs faint fill under curve.
    let mut on_curve = vec![vec![false; plot_cols]; height_rows];

    // Braille dot bit positions for (dx in 0..2, dy in 0..4 top-to-bottom):
    const DOT_BIT: [[u8; 4]; 2] = [
        [0x01, 0x02, 0x04, 0x40], // left column (dots 1,2,3,7)
        [0x08, 0x10, 0x20, 0x80], // right column (dots 4,5,6,8)
    ];

    let set_px = |bits: &mut [Vec<u8>], x: usize, y_from_top: usize| {
        if x < sub_w && y_from_top < sub_h {
            let col = x / 2;
            let row = y_from_top / 4;
            let dx = x % 2;
            let dy = y_from_top % 4;
            bits[row][col] |= DOT_BIT[dx][dy];
        }
    };

    if !finite.is_empty() {
        // Right-align samples so the newest data enters from the right like a real oscilloscope!
        let n = finite.len();
        let visible_n = n.min(sub_w);
        let slice = &finite[n - visible_n..];
        let x_start = sub_w - visible_n;

        let to_y = |val: f64| -> usize {
            let norm = ((val - y_min) / span).clamp(0.0, 1.0);
            let y_up = (norm * (sub_h - 1) as f64).round() as usize;
            (sub_h - 1).saturating_sub(y_up)
        };

        let mut prev_y: Option<usize> = None;
        for (i, &val) in slice.iter().enumerate() {
            let x = x_start + i;
            let y = to_y(val);
            set_px(&mut bits, x, y);
            on_curve[y / 4][x / 2] = true;
            // Connect steep vertical jumps cleanly between adjacent samples.
            if let Some(py) = prev_y {
                let lo = py.min(y);
                let hi = py.max(y);
                for yy in lo..=hi {
                    set_px(&mut bits, x, yy);
                    on_curve[yy / 4][x / 2] = true;
                }
            }
            // Subtle cyberpunk scanline fill below curve (every 2nd vertical dot on alternating x).
            if val > y_min + 1e-6 {
                let mut fy = y + 2;
                while fy < sub_h {
                    if (fy + x).is_multiple_of(2) {
                        set_px(&mut bits, x, fy);
                    }
                    fy += 2;
                }
            }
            prev_y = Some(y);
        }
    }

    let fmt_axis = |v: f64| -> String {
        if v >= 1000.0 {
            format!("{:>5.0}{}", v / 1000.0, if unit == "ms" { "s" } else { "k" })
        } else if v >= 100.0 {
            format!("{:>6.0}", v)
        } else if v >= 10.0 {
            format!("{:>6.1}", v)
        } else {
            format!("{:>6.2}", v)
        }
    };

    let mut out = Vec::with_capacity(height_rows);
    for r in 0..height_rows {
        let y_lbl = if r == 0 {
            fmt_axis(y_max)
        } else if r == height_rows - 1 {
            fmt_axis(y_min)
        } else if r == height_rows / 2 {
            fmt_axis((y_max + y_min) * 0.5)
        } else {
            "      ".to_owned()
        };
        let mut line = format!("{} {}", st.muted(&y_lbl), st.border("┤"));
        let row_t = if height_rows > 1 {
            1.0 - (r as f64 / (height_rows - 1) as f64)
        } else {
            1.0
        };
        for c in 0..plot_cols {
            let mask = bits[r][c];
            if mask == 0 {
                // Subtle horizontal baseline/midline telemetry dots
                if r == height_rows - 1 {
                    line.push_str(&st.grid("┈"));
                } else if r == height_rows / 2 && c.is_multiple_of(3) {
                    line.push_str(&st.grid("·"));
                } else {
                    line.push(' ');
                }
            } else {
                let ch = char::from_u32(0x2800 + mask as u32)
                    .unwrap_or('⣿')
                    .to_string();
                let bright = on_curve[r][c];
                let painted = match theme {
                    ChartTheme::CyberVelocity => {
                        if row_t >= 0.72 {
                            if bright { st.magenta_bold(&ch) } else { st.magenta(&ch) }
                        } else if row_t >= 0.35 {
                            if bright { st.cyan_bold(&ch) } else { st.cyan(&ch) }
                        } else if bright {
                            st.indigo_bold(&ch)
                        } else {
                            st.indigo(&ch)
                        }
                    }
                    ChartTheme::ThermalMem => {
                        if row_t >= 0.75 {
                            if bright { st.amber_bold(&ch) } else { st.amber(&ch) }
                        } else if row_t >= 0.35 {
                            if bright { st.green_bold(&ch) } else { st.green(&ch) }
                        } else if bright {
                            st.cyan(&ch)
                        } else {
                            st.border_glow(&ch)
                        }
                    }
                    ChartTheme::PlasmaLatency => {
                        if row_t >= 0.65 {
                            if bright { st.red_bold(&ch) } else { st.magenta(&ch) }
                        } else if bright {
                            st.indigo_bold(&ch)
                        } else {
                            st.indigo(&ch)
                        }
                    }
                };
                line.push_str(&painted);
            }
        }
        out.push(line);
    }
    out
}

/// Render a horizontal neon bar chart (great for `inspect` dtype distribution & stats).
pub fn render_hbar_chart(
    st: Style,
    rows: &[(String, f64, String)],
    bar_width: usize,
) -> Vec<String> {
    let max_val = rows
        .iter()
        .map(|(_, v, _)| *v)
        .fold(0.0f64, f64::max)
        .max(1e-9);
    let lbl_w = rows.iter().map(|(l, _, _)| l.len()).max().unwrap_or(6).max(6);
    let themes = [
        BarTheme::Cyan,
        BarTheme::Violet,
        BarTheme::Emerald,
        BarTheme::Thermal,
    ];
    rows.iter()
        .enumerate()
        .map(|(idx, (label, val, detail))| {
            let ratio = (*val / max_val).clamp(0.0, 1.0);
            let bar = render_hud_bar(st, ratio, bar_width, themes[idx % themes.len()]);
            format!(
                "{}  {bar}  {}",
                st.cyan_bold(&format!("{label:<lbl_w$}")),
                st.white_bold(detail),
            )
        })
        .collect()
}

// ============================================================================
// Cyberpunk Banner & Animated Neural Pulse Spinner
// ============================================================================

/// Cyberpunk neon-gradient header banner for help, serve, chat, and inspect.
fn metal_version_badge() -> &'static str {
    unsafe extern "C" {
        fn emlx_metal_runtime_version() -> u32;
    }
    // SAFETY: pure C function querying macOS Metal availability and env cap.
    match unsafe { emlx_metal_runtime_version() } {
        410 => "METAL 4.1",
        400 => "METAL 4.0",
        _ => "METAL 3",
    }
}

pub fn banner(st: Style) -> String {
    let mut out = String::new();
    let logo = [
        ("▀█▀ █▄ █ █▀▀ █▀▀ █▀█ █▀█ ▄▀█ ▀▄▀", (0, 245, 255), 51u8),
        (" █  █ ▀█ █▀  ██▄ █▀▄ █▀▄ █▀█ █ █", (128, 120, 255), 111u8),
        ("▀▀▀ ▀  ▀ ▀   ▀▀▀ ▀ ▀ ▀ ▀ ▀ ▀ ▀ ▀", (255, 42, 133), 199u8),
    ];
    out.push('\n');
    for (i, (row, (r, g, b), f256)) in logo.iter().enumerate() {
        out.push_str("  ");
        out.push_str(&st.rgb(*r, *g, *b, *f256, true, row));
        if i == 0 {
            out.push_str("   ");
            out.push_str(&st.badge_magenta(&format!("v{VERSION}")));
            out.push(' ');
            out.push_str(&st.badge_cyan(metal_version_badge()));
            out.push(' ');
            out.push_str(&st.badge_indigo("NEURAL DECK"));
        } else if i == 1 {
            out.push_str("   ");
            out.push_str(&st.white_bold("Apple Silicon LLM Inference & Speculative Serving Engine"));
        } else if i == 2 {
            out.push_str("   ");
            out.push_str(&st.muted("SYS::RUST // NATIVE-METAL // ESURGE-BATCH // DFLASH2+MTP"));
        }
        out.push('\n');
    }
    out.push_str(&format!(
        "  {}\n\n",
        st.border_glow("◢━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━◣")
    ));
    out
}

/// Animated cyberpunk plasma scanner spinner on TTY stderr; silent single line when non-TTY.
pub struct Spinner {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    started: Instant,
    st: Style,
    label: String,
}

impl Spinner {
    pub fn start(label: impl Into<String>) -> Self {
        let label = label.into();
        let st = Style::stderr();
        let stop = Arc::new(AtomicBool::new(false));
        let started = Instant::now();
        let handle = if st.tty {
            let stop_c = Arc::clone(&stop);
            let lbl = label.clone();
            Some(thread::spawn(move || {
                const GLYPHS: [&str; 8] = ["◢", "◣", "◤", "◥", "◈", "◇", "◈", "⟁"];
                const TRACK: usize = 12;
                let mut i = 0usize;
                let mut err = io::stderr();
                while !stop_c.load(Ordering::Relaxed) {
                    let elapsed = started.elapsed().as_secs_f32();
                    // Ping-pong glowing beam along 12-cell scanner bar
                    let cycle = TRACK * 2 - 2;
                    let pos = i % cycle;
                    let head = if pos < TRACK { pos } else { cycle - pos };
                    let mut bar = String::with_capacity(TRACK * 12);
                    for c in 0..TRACK {
                        let d = c.abs_diff(head);
                        let seg = match d {
                            0 => st.magenta_bold("█"),
                            1 => st.cyan_bold("▓"),
                            2 => st.indigo("▒"),
                            _ => st.grid("░"),
                        };
                        bar.push_str(&seg);
                    }
                    let _ = write!(
                        err,
                        "\r\x1b[2K  {} {} {} {} {}",
                        st.cyan_bold(GLYPHS[i % GLYPHS.len()]),
                        st.border("["),
                        bar,
                        st.border("]"),
                        format!("{} {}", st.white_bold(&lbl), st.muted(&format!("{elapsed:.1}s"))),
                    );
                    let _ = err.flush();
                    i += 1;
                    thread::sleep(Duration::from_millis(70));
                }
            }))
        } else {
            None
        };
        Self {
            stop,
            handle,
            started,
            st,
            label,
        }
    }

    pub fn finish_ok(mut self, summary: &str) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        let secs = self.started.elapsed().as_secs_f32();
        let mut err = io::stderr();
        if self.st.tty {
            let _ = writeln!(
                err,
                "\r\x1b[2K  {} {} {}",
                self.st.green_bold("◢ ONLINE ◣"),
                summary,
                self.st.muted(&format!("({secs:.2}s)")),
            );
        } else {
            let _ = writeln!(err, "ready: {summary} ({secs:.2}s)");
        }
    }

    pub fn finish_err(mut self, msg: &str) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        let mut err = io::stderr();
        if self.st.tty {
            let _ = writeln!(
                err,
                "\r\x1b[2K  {} {}: {}",
                self.st.red_bold("◢ FAULT ◣"),
                self.label,
                msg,
            );
        }
    }
}

impl Drop for Spinner {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Print a cleanly styled error message to stderr.
pub fn print_error(msg: &str) {
    let st = Style::stderr();
    if st.color {
        eprintln!("\n  {} {}\n", st.red_bold("◢ ERROR ◣"), msg);
    } else {
        eprintln!("inferrax: {msg}");
    }
}

/// Format an HH:MM:SS UTC clock stamp without external crates.
pub fn clock_hms() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let day_secs = secs % 86400;
    let h = day_secs / 3600;
    let m = (day_secs % 3600) / 60;
    let s = day_secs % 60;
    format!("{h:02}:{m:02}:{s:02}")
}

/// Format elapsed seconds as `HH:MM:SS`.
pub fn fmt_uptime(secs: u64) -> String {
    let h = secs / 3600;
    let m = (secs % 3600) / 60;
    let s = secs % 60;
    format!("{h:02}:{m:02}:{s:02}")
}

/// Format a byte count into human-friendly MiB / GiB.
pub fn fmt_bytes(bytes: usize) -> String {
    if bytes == 0 {
        return "0 B".into();
    }
    let gib = bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    if gib >= 1.0 {
        format!("{gib:.2} GiB")
    } else {
        let mib = bytes as f64 / (1024.0 * 1024.0);
        format!("{mib:.1} MiB")
    }
}

/// Format a count with thousands commas (e.g. `131,072`).
pub fn fmt_num(n: usize) -> String {
    let s = n.to_string();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(b as char);
    }
    out
}

// ============================================================================
// Live Cyberpunk Telemetry Dashboard for `inferrax serve`
// ============================================================================

/// RAII alternate-screen + hidden-cursor guard. Restores terminal cleanly on drop.
pub struct TuiGuard {
    active: bool,
}

impl TuiGuard {
    pub fn enter() -> Self {
        let mut err = io::stderr();
        // Enter alternate screen buffer, hide cursor, clear screen.
        let _ = write!(err, "\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H");
        let _ = err.flush();
        Self { active: true }
    }

    pub fn leave(&mut self) {
        if self.active {
            self.active = false;
            let mut err = io::stderr();
            let _ = write!(err, "\x1b[?25h\x1b[?1049l");
            let _ = err.flush();
        }
    }
}

impl Drop for TuiGuard {
    fn drop(&mut self) {
        self.leave();
    }
}

/// Static server metadata displayed in the cyberpunk dashboard header & footer.
#[derive(Clone, Debug)]
pub struct DashboardMeta {
    pub addr: String,
    pub model_name: String,
    pub template: String,
    pub thinking: String,
    pub weights_fmt: String,
    pub act_quant: String,
    pub max_model_len: usize,
    pub concurrency: usize,
    pub token_budget: usize,
    pub spec_label: String,
    pub kv_fmt: String,
    pub expert_budget_bytes: usize,
    pub total_ram_bytes: u64,
}

/// Live in-flight request row for the Neural Stream panel.
#[derive(Clone, Debug)]
pub struct LiveReqView {
    pub method: String,
    pub path: String,
    pub stream: bool,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub output_tokens: usize,
    pub elapsed_ms: f64,
    pub ttft_ms: Option<f64>,
    pub live_tok_s: f64,
}

/// Completed request record shown in the Neural Stream panel.
#[derive(Clone, Debug)]
pub struct CompletedReqView {
    pub clock: String,
    pub method: String,
    pub path: String,
    pub status: u16,
    pub stream: bool,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub miss_lcp: usize,
    pub miss_cached_len: usize,
    pub output_tokens: usize,
    pub elapsed_ms: f64,
    pub ttft_ms: Option<f64>,
    pub tok_s: f64,
    pub used_thinking: bool,
    pub used_tools: bool,
}

/// Snapshot fed into [`DashboardState::render_frame`] every refresh tick.
#[derive(Clone, Debug, Default)]
pub struct DashboardSample {
    pub active_requests: usize,
    pub total_requests: u64,
    pub total_tokens_generated: u64,
    pub prefix_capacity: usize,
    pub prefix_entries: usize,
    pub prefix_hits: usize,
    pub prefix_misses: usize,
    pub prefix_cached_tokens: usize,
    pub draft_verified: usize,
    pub draft_accepted: usize,
    pub draft_replayed: usize,
    pub expert_resident_bytes: usize,
    pub expert_hits: usize,
    pub expert_misses: usize,
    pub shared_cache_bytes: usize,
    pub phys_footprint_bytes: u64,
    pub phys_footprint_peak_bytes: u64,
    pub metal_allocated_bytes: u64,
    pub in_flight: Vec<LiveReqView>,
    pub recent: Vec<CompletedReqView>,
}

/// Rolling telemetry history for the live cyberpunk serve dashboard.
pub struct DashboardState {
    started: Instant,
    last_sample_at: Instant,
    last_total_tokens: u64,
    tick: usize,
    pub tps_history: VecDeque<f64>,
    pub mem_gib_history: VecDeque<f64>,
    pub ttft_ms_history: VecDeque<f64>,
    pub peak_tps: f64,
    last_completed_count: u64,
}

impl DashboardState {
    const MAX_SAMPLES: usize = 96;

    pub fn new() -> Self {
        let now = Instant::now();
        Self {
            started: now,
            last_sample_at: now,
            last_total_tokens: 0,
            tick: 0,
            tps_history: VecDeque::with_capacity(Self::MAX_SAMPLES),
            mem_gib_history: VecDeque::with_capacity(Self::MAX_SAMPLES),
            ttft_ms_history: VecDeque::with_capacity(Self::MAX_SAMPLES),
            peak_tps: 0.0,
            last_completed_count: 0,
        }
    }

    /// Ingest a fresh server snapshot and update live oscilloscope series.
    pub fn push_sample(&mut self, s: &DashboardSample) {
        self.tick = self.tick.wrapping_add(1);
        let now = Instant::now();
        let dt = now.duration_since(self.last_sample_at).as_secs_f64().max(0.05);
        let d_tok = s.total_tokens_generated.saturating_sub(self.last_total_tokens);
        self.last_total_tokens = s.total_tokens_generated;
        self.last_sample_at = now;

        // Instantaneous decode tok/s across engine; also capture bursty request tok/s
        // when a short request completes inside one tick.
        let mut inst_tps = d_tok as f64 / dt;
        if inst_tps < 0.1 && s.recent.len() as u64 != self.last_completed_count {
            if let Some(last) = s.recent.last() {
                if last.tok_s > inst_tps {
                    inst_tps = last.tok_s;
                }
            }
        }
        if inst_tps > self.peak_tps {
            self.peak_tps = inst_tps;
        }
        if self.tps_history.len() >= Self::MAX_SAMPLES {
            self.tps_history.pop_front();
        }
        self.tps_history.push_back(inst_tps);

        let mem_gib = s.phys_footprint_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        if self.mem_gib_history.len() >= Self::MAX_SAMPLES {
            self.mem_gib_history.pop_front();
        }
        self.mem_gib_history.push_back(mem_gib);

        // Sync TTFT history from completed requests
        if s.recent.len() as u64 != self.last_completed_count {
            self.last_completed_count = s.recent.len() as u64;
            self.ttft_ms_history.clear();
            for r in &s.recent {
                if let Some(ttft) = r.ttft_ms {
                    self.ttft_ms_history.push_back(ttft);
                }
            }
        }
    }

    /// Render a complete cyberpunk terminal frame sized to `(cols, rows)`.
    pub fn render_frame(
        &self,
        st: Style,
        meta: &DashboardMeta,
        s: &DashboardSample,
        cols: usize,
        rows: usize,
    ) -> String {
        let w = cols.clamp(76, 168);
        let wide = w >= 104;
        let pulse = match self.tick % 4 {
            0 => st.green_bold("◈ LIVE"),
            1 => st.cyan_bold("◇ LIVE"),
            2 => st.green_bold("◈ LIVE"),
            _ => st.magenta_bold("⟁ LIVE"),
        };
        let cur_tps = self.tps_history.back().copied().unwrap_or(0.0);
        let active_tps: Vec<f64> = self.tps_history.iter().copied().filter(|&v| v > 0.5).collect();
        let avg_tps = if active_tps.is_empty() {
            0.0
        } else {
            active_tps.iter().sum::<f64>() / active_tps.len() as f64
        };
        let uptime = fmt_uptime(self.started.elapsed().as_secs());

        let mut lines_out: Vec<String> = Vec::with_capacity(rows);

        // 1) CYBERPUNK TOP COMMAND DECK BAR
        let top_left = format!(
            "{} {} {} {}",
            st.cyan_bold("INFERRAX"),
            st.magenta_bold(&format!("v{VERSION}")),
            st.border("//"),
            st.badge_cyan(metal_version_badge()),
        );
        let live_speed_badge = if cur_tps >= 1.0 {
            st.badge_magenta(&format!("⚡ {cur_tps:.1} tok/s"))
        } else if s.active_requests > 0 {
            st.badge_amber("◈ PREFILLING")
        } else {
            st.badge_indigo("IDLE")
        };
        let top_right = format!(
            "{pulse}  {}  {live_speed_badge}  {} {}",
            st.white_bold(&format!("http://{}", meta.addr)),
            st.muted("UP"),
            st.cyan(&uptime),
        );
        let header_line1 = {
            let l_vis = visible_len(&top_left);
            let r_vis = visible_len(&top_right);
            let inner = w.saturating_sub(4);
            let gap = inner.saturating_sub(l_vis + r_vis).max(1);
            format!("{top_left}{}{top_right}", " ".repeat(gap))
        };
        let header_line2 = format!(
            "{} {}  {} {}  {} {}  {} {}  {} {}  {} {}/{}",
            st.muted("MODEL"),
            st.white_bold(&meta.model_name),
            st.muted("QUANT"),
            st.cyan_bold(&format!("{}/{}", meta.weights_fmt, meta.act_quant)),
            st.muted("CTX"),
            st.cyan(&fmt_num(meta.max_model_len)),
            st.muted("SPEC"),
            st.green_bold(&meta.spec_label),
            st.muted("KV"),
            st.indigo(&meta.kv_fmt),
            st.muted("SLOTS"),
            if s.active_requests > 0 {
                st.magenta_bold(&s.active_requests.to_string())
            } else {
                st.white_bold("0")
            },
            st.muted(&meta.concurrency.to_string()),
        );
        let hdr_panel = render_hud_panel(
            st,
            &st.cyan_bold("NEURAL TELEMETRY DECK"),
            &format!("{} {}", st.indigo(&meta.template), st.amber(&format!("◈{}", meta.thinking))),
            &[header_line1, header_line2],
            w,
        );
        lines_out.extend(hdr_panel);

        // 2) DUAL HIGH-RES 2x4 BRAILLE OSCILLOSCOPE CHARTS
        let chart_h = if rows >= 36 { 5 } else if rows >= 28 { 4 } else { 3 };
        let tps_vec: Vec<f64> = self.tps_history.iter().copied().collect();
        let mem_vec: Vec<f64> = self.mem_gib_history.iter().copied().collect();
        let ttft_vec: Vec<f64> = self.ttft_ms_history.iter().copied().collect();

        let tps_tag = format!(
            "{} {} {} {}",
            st.cyan_bold(&format!("{cur_tps:.1}")),
            st.muted("avg"),
            st.indigo(&format!("{avg_tps:.1}")),
            st.magenta_bold(&format!("pk:{:.1}", self.peak_tps)),
        );
        let mem_cur_gib = s.phys_footprint_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let mem_pk_gib = s.phys_footprint_peak_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let mem_tag = format!(
            "{} {} {}",
            st.green_bold(&format!("{mem_cur_gib:.1}G")),
            st.muted("pk"),
            st.amber(&format!("{mem_pk_gib:.1}G")),
        );

        if wide {
            let left_w = w / 2;
            let right_w = w - left_w - 1;
            let mut left_body = render_braille_chart(
                st,
                &tps_vec,
                left_w.saturating_sub(4),
                chart_h,
                ChartTheme::CyberVelocity,
                "tok/s",
                true,
            );
            left_body.push(format!(
                "{} {}   {} {}",
                st.muted("TOKENS OUT"),
                st.cyan_bold(&fmt_num(s.total_tokens_generated as usize)),
                st.muted("REQUESTS"),
                st.white_bold(&s.total_requests.to_string()),
            ));
            let left_panel = render_hud_panel(
                st,
                &st.cyan_bold("THROUGHPUT WAVEFORM"),
                &tps_tag,
                &left_body,
                left_w,
            );

            let mut right_body = render_braille_chart(
                st,
                &mem_vec,
                right_w.saturating_sub(4),
                chart_h,
                ChartTheme::ThermalMem,
                "GiB",
                false,
            );
            let spark_w = right_w.saturating_sub(28).clamp(8, 28);
            let ttft_last = ttft_vec
                .last()
                .map(|v| format!("{v:.0}ms"))
                .unwrap_or_else(|| "—".into());
            right_body.push(format!(
                "{} {}  {}",
                st.muted("TTFT"),
                st.indigo_bold(&ttft_last),
                render_sparkline(st, &ttft_vec, spark_w),
            ));
            let right_panel = render_hud_panel(
                st,
                &st.green_bold("UNIFIED MEMORY & TTFT"),
                &mem_tag,
                &right_body,
                right_w,
            );
            lines_out.extend(join_panels_lr(&left_panel, &right_panel));
        } else {
            let mut body = render_braille_chart(
                st,
                &tps_vec,
                w.saturating_sub(4),
                chart_h,
                ChartTheme::CyberVelocity,
                "tok/s",
                true,
            );
            body.push(format!(
                "{} {}   {} {}   {} {}",
                st.muted("MEM"),
                st.green_bold(&format!("{mem_cur_gib:.1}G (pk {mem_pk_gib:.1}G)")),
                st.muted("OUT"),
                st.cyan_bold(&fmt_num(s.total_tokens_generated as usize)),
                st.muted("TTFT"),
                render_sparkline(st, &ttft_vec, 16),
            ));
            lines_out.extend(render_hud_panel(
                st,
                &st.cyan_bold("THROUGHPUT WAVEFORM"),
                &tps_tag,
                &body,
                w,
            ));
        }

        // 3) TACTICAL SUBSYSTEM HUD GAUGES (EXPERTS • PREFIX CACHE • SPECULATION • UNIFIED RAM)
        let bar_w = if wide { 14 } else { 10 };
        let exp_ratio = if meta.expert_budget_bytes > 0 {
            s.expert_resident_bytes as f64 / meta.expert_budget_bytes as f64
        } else {
            0.0
        };
        let exp_total_io = s.expert_hits + s.expert_misses;
        let exp_hit_pct = if exp_total_io > 0 {
            100.0 * s.expert_hits as f64 / exp_total_io as f64
        } else {
            100.0
        };
        let g_expert = format!(
            "{} {} {} {}",
            st.amber_bold("EXPERTS"),
            render_hud_bar(st, exp_ratio, bar_w, BarTheme::Thermal),
            st.white_bold(&format!(
                "{}/{}",
                fmt_bytes(s.expert_resident_bytes),
                fmt_bytes(meta.expert_budget_bytes)
            )),
            st.muted(&format!("hit:{exp_hit_pct:.0}%")),
        );

        let pc_total = s.prefix_hits + s.prefix_misses;
        let pc_ratio = if pc_total > 0 {
            s.prefix_hits as f64 / pc_total as f64
        } else if s.prefix_capacity > 0 {
            s.prefix_entries as f64 / s.prefix_capacity as f64
        } else {
            0.0
        };
        let g_prefix = format!(
            "{} {} {} {}",
            st.green_bold("PREFIX "),
            render_hud_bar(st, pc_ratio, bar_w, BarTheme::Emerald),
            st.green(&format!("{}/{} slots", s.prefix_entries, s.prefix_capacity)),
            st.muted(&format!(
                "{}H/{}M {}tok",
                s.prefix_hits,
                s.prefix_misses,
                fmt_num(s.prefix_cached_tokens)
            )),
        );

        let spec_ratio = if s.draft_verified > 0 {
            s.draft_accepted as f64 / s.draft_verified as f64
        } else {
            0.0
        };
        let g_spec = format!(
            "{} {} {} {}",
            st.indigo_bold("SPEC   "),
            render_hud_bar(st, spec_ratio, bar_w, BarTheme::Violet),
            if s.draft_verified > 0 {
                st.cyan_bold(&format!("{:.1}%", spec_ratio * 100.0))
            } else {
                st.muted("standby")
            },
            st.muted(&format!(
                "{}/{} (rep:{})",
                s.draft_accepted, s.draft_verified, s.draft_replayed
            )),
        );

        let ram_ratio = if meta.total_ram_bytes > 0 {
            s.phys_footprint_bytes as f64 / meta.total_ram_bytes as f64
        } else {
            0.0
        };
        let g_ram = format!(
            "{} {} {} {}",
            st.cyan_bold("UNIFIED"),
            render_hud_bar(st, ram_ratio, bar_w, BarTheme::Thermal),
            st.white_bold(&format!(
                "{}/{}",
                fmt_bytes(s.phys_footprint_bytes as usize),
                fmt_bytes(meta.total_ram_bytes as usize)
            )),
            st.muted(&format!(
                "mtl:{} shr:{}",
                fmt_bytes(s.metal_allocated_bytes as usize),
                fmt_bytes(s.shared_cache_bytes)
            )),
        );

        let gauge_lines = if wide {
            let col_w = (w.saturating_sub(6)) / 2;
            vec![
                format!("{}  {}", fit_ansi(&g_expert, col_w), fit_ansi(&g_prefix, col_w)),
                format!("{}  {}", fit_ansi(&g_spec, col_w), fit_ansi(&g_ram, col_w)),
            ]
        } else {
            vec![g_expert, g_prefix, g_spec, g_ram]
        };
        lines_out.extend(render_hud_panel(
            st,
            &st.indigo_bold("SUBSYSTEM TELEMETRY"),
            &st.muted("M5-MAX // UNIFIED"),
            &gauge_lines,
            w,
        ));

        // 4) LIVE NEURAL STREAM (IN-FLIGHT + RECENT REQUESTS)
        // Compute exact remaining rows so the full frame fits inside `rows` without scrolling!
        let footer_rows = 1usize;
        let chrome_rows = 2usize; // top + bottom border of stream panel
        let avail_stream = rows
            .saturating_sub(lines_out.len() + footer_rows + chrome_rows)
            .clamp(3, 18);

        let mut stream_lines: Vec<String> = Vec::with_capacity(avail_stream);
        let spin_glyph = ["◢", "◣", "◤", "◥"][self.tick % 4];
        for req in &s.in_flight {
            if stream_lines.len() >= avail_stream {
                break;
            }
            let status_part = if req.ttft_ms.is_some() {
                st.magenta_bold(&format!("{spin_glyph} STREAM"))
            } else {
                st.amber_bold(&format!("{spin_glyph} PREFILL"))
            };
            let cache_str = if req.cached_tokens > 0 {
                format!(" {}", st.green(&format!("({} cached)", req.cached_tokens)))
            } else {
                String::new()
            };
            let spd = if req.live_tok_s > 0.1 {
                st.cyan_bold(&format!("{:6.1} tok/s", req.live_tok_s))
            } else {
                st.amber(&format!("{:5.0}ms...", req.elapsed_ms))
            };
            stream_lines.push(format!(
                "{status_part}  {} {:<20}  {:>5} in{cache_str} {} {:>4} out   {spd}",
                st.white_bold(&req.method),
                req.path,
                req.prompt_tokens,
                st.magenta("→"),
                req.output_tokens,
            ));
        }

        let max_req_tps = s
            .recent
            .iter()
            .map(|r| r.tok_s)
            .fold(self.peak_tps.max(10.0), f64::max);
        let remaining = avail_stream.saturating_sub(stream_lines.len());
        let start_idx = s.recent.len().saturating_sub(remaining);
        for req in s.recent[start_idx..].iter().rev() {
            let status_s = format!("{}", req.status);
            let status_col = if req.status < 300 {
                st.green_bold(&status_s)
            } else if req.status < 500 {
                st.amber_bold(&status_s)
            } else {
                st.red_bold(&status_s)
            };
            let cache_part = if req.cached_tokens > 0 {
                format!(" {}", st.green(&format!("({}⚡)", req.cached_tokens)))
            } else if req.miss_cached_len > 0 && req.miss_lcp > 0 {
                format!(" {}", st.muted(&format!("(miss@{}/{})", req.miss_lcp, req.miss_cached_len)))
            } else {
                String::new()
            };
            let speed_s = if req.tok_s > 0.0 {
                let ratio = (req.tok_s / max_req_tps).clamp(0.0, 1.0);
                let mini = if wide {
                    format!(" {}", render_hud_bar(st, ratio, 6, BarTheme::Cyan))
                } else {
                    String::new()
                };
                format!("{}{mini}", st.cyan_bold(&format!("{:6.1} t/s", req.tok_s)))
            } else {
                st.muted("     - t/s")
            };
            let lat = if let Some(ttft) = req.ttft_ms {
                st.muted(&format!("ttft {:>5.0}ms  tot {:>5.0}ms", ttft, req.elapsed_ms))
            } else {
                st.muted(&format!("tot {:>5.0}ms", req.elapsed_ms))
            };
            let mut badges = String::new();
            if req.stream {
                badges.push_str(&format!(" {}", st.muted("sse")));
            }
            if req.cached_tokens > 0 {
                badges.push_str(&format!(" {}", st.green_bold("⚡cache")));
            }
            if req.used_thinking {
                badges.push_str(&format!(" {}", st.indigo("◈think")));
            }
            if req.used_tools {
                badges.push_str(&format!(" {}", st.amber("⚙tool")));
            }
            stream_lines.push(format!(
                "{}  {status_col}  {} {:<19} {:>5} in{cache_part} {} {:>4} out  {speed_s}  {lat}{badges}",
                st.muted(&req.clock),
                st.white_bold(&req.method),
                req.path,
                req.prompt_tokens,
                st.muted("→"),
                req.output_tokens,
            ));
        }

        if stream_lines.is_empty() {
            stream_lines.push(format!(
                "{}  {} {}",
                st.cyan("◈"),
                st.muted("Awaiting neural links on"),
                st.white_bold(&format!("http://{}/v1  •  http://{}/v1/messages", meta.addr, meta.addr)),
            ));
            stream_lines.push(format!(
                "{}  {}",
                st.indigo("▸"),
                st.dim(&format!(
                    "Claude Code: ANTHROPIC_BASE_URL=http://{} ANTHROPIC_API_KEY=local",
                    meta.addr
                )),
            ));
        }
        while stream_lines.len() < avail_stream {
            stream_lines.push(String::new());
        }

        let stream_tag = format!(
            "{} active  •  {} total",
            if s.active_requests > 0 {
                st.magenta_bold(&s.active_requests.to_string())
            } else {
                st.muted("0")
            },
            st.white_bold(&s.total_requests.to_string()),
        );
        lines_out.extend(render_hud_panel(
            st,
            &st.magenta_bold("LIVE NEURAL STREAM"),
            &stream_tag,
            &stream_lines,
            w,
        ));

        // 5) FOOTER BAR
        let footer = format!(
            "  {} {}  {}  {} {}  {}  {}",
            st.cyan("OAI"),
            st.muted(&format!("http://{}/v1", meta.addr)),
            st.border("│"),
            st.indigo("ANTHROPIC"),
            st.muted(&format!("http://{}", meta.addr)),
            st.border("│"),
            st.muted("Ctrl-C: detach & print session debrief"),
        );
        lines_out.push(truncate_ansi(&footer, w));

        let mut frame = String::with_capacity(lines_out.len() * (w + 32));
        frame.push_str("\x1b[H");
        for (idx, line) in lines_out.iter().enumerate() {
            frame.push_str(line);
            frame.push_str("\x1b[K");
            if idx + 1 < lines_out.len() {
                frame.push('\n');
            }
        }
        frame.push_str("\x1b[J");
        frame
    }
}

impl Default for DashboardState {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Help & Plain Access Log Output
// ============================================================================

/// Print main `--help` output to `stdout` (or `stderr` on usage error).
pub fn print_help(to_stderr: bool) {
    let st = if to_stderr { Style::stderr() } else { Style::stdout() };
    let mut s = String::new();
    s.push_str(&banner(st));

    let section = |title: &str| {
        format!(
            "  {} {}\n",
            st.magenta_bold("◢"),
            st.indigo_bold(title)
        )
    };
    let row = |cmd: &str, args: &str, desc: &str| {
        let lhs = if args.is_empty() {
            st.cyan_bold(cmd)
        } else {
            format!("{} {}", st.cyan_bold(cmd), st.muted(args))
        };
        let pad = 34usize.saturating_sub(visible_len(&lhs));
        format!("    {lhs}{} {}\n", " ".repeat(pad), desc)
    };

    s.push_str(&format!(
        "  {} {} {}\n\n",
        st.white_bold("Usage:"),
        st.cyan_bold("inferrax"),
        st.muted("<command> [options]")
    ));

    s.push_str(&section("SERVING & INTERACTIVE DECK"));
    s.push_str(&row("serve", "<DIR> [options]", "Live Cyberpunk HUD + OpenAI/Anthropic HTTP/SSE server"));
    s.push_str(&row("chat", "<DIR> [options]", "Interactive terminal chat with live speed charts & cache HUD"));
    s.push('\n');

    s.push_str(&section("GENERATION & BATCHING"));
    s.push_str(&row("generate", "<DIR> <PROMPT> <N>", "Stream greedy text generation from a prompt"));
    s.push_str(&row("decode", "<DIR> <IDS> <N>", "Run raw comma-separated token IDs"));
    s.push_str(&row("batch", "<DIR> <N> <CC> <BUDGET> ...", "Continuous-batched generation across multiple prompts"));
    s.push('\n');

    s.push_str(&section("BENCHMARKS & DIAGNOSTICS"));
    s.push_str(&row("bench-decode", "<DIR> <PROMPT> <N>", "JSON decode latency, TTFT, and cache telemetry"));
    s.push_str(&row("bench-batch", "<DIR> <N> <CC> <BUDGET> ...", "JSON batched + speculative throughput benchmark"));
    s.push_str(&row("inspect", "<DIR> [FILTER]", "Inspect SafeTensors architecture & quantization bar chart"));
    s.push_str(&row("bench", "[--small]", "Microbenchmark verified resident Metal MoE block"));
    s.push('\n');

    s.push_str(&section("QUICK LAUNCH"));
    s.push_str(&format!(
        "    {} {}\n",
        st.magenta_bold("❯"),
        st.white_bold("inferrax serve <MODEL_DIR> --quant mxfp4 --max-model-len 131072 --cc 4")
    ));
    s.push_str(&format!(
        "    {} {}\n",
        st.magenta_bold("❯"),
        st.white_bold("inferrax chat  <MODEL_DIR> --draft <DFLASH2_DIR> --thinking high")
    ));
    s.push('\n');
    s.push_str(&format!(
        "  Run {} for detailed flags on any command.\n\n",
        st.cyan("inferrax help <command>")
    ));

    if to_stderr {
        eprint!("{s}");
    } else {
        print!("{s}");
    }
}

/// Print subcommand-specific help.
pub fn print_subcommand_help(cmd: &str) {
    let st = Style::stdout();
    let mut s = String::new();
    s.push_str(&banner(st));
    let flag = |f: &str, desc: &str| {
        let lhs = st.cyan(f);
        let pad = 34usize.saturating_sub(visible_len(&lhs));
        format!("    {lhs}{} {desc}\n", " ".repeat(pad))
    };

    match cmd {
        "serve" => {
            s.push_str(&format!(
                "  {} {} {}\n\n",
                st.white_bold("Usage:"),
                st.cyan_bold("inferrax serve"),
                st.muted("<MODEL_DIR> [options]")
            ));
            s.push_str(&format!("  {} {}\n", st.magenta_bold("◢"), st.indigo_bold("NETWORK & MODEL")));
            s.push_str(&flag("--host <HOST>", "Bind address (default: 127.0.0.1)"));
            s.push_str(&flag("--port <PORT>", "Listen port (default: 8080)"));
            s.push_str(&flag("--model-name <NAME>", "Advertised model ID (default: directory name)"));
            s.push_str(&flag("--lora <DIR>", "PEFT LoRA adapter directory (2D dense + 3D MoE expert adapters)"));
            s.push_str(&flag("--quant, --model-format <FMT>", "Target weight format: native, nvfp4, mxfp4, int4-row, int8-row, mxfp8, nvfp8, int4, int8, fp16, bf16"));
            s.push_str(&flag("--act-quant <MODE>", "Activation quant: auto (default), int8 (120T W8A8/90T W4A8), fp8, mxfp4, off"));
            s.push_str(&flag("--max-model-len <N>", "Max context length (default: 32768 for Qwen4/Mistral5)"));
            s.push_str(&flag("--concurrency, --cc <N>", "Max concurrent active requests (default: 8)"));
            s.push_str(&flag("--token-budget <N>", "Scheduled positions per scheduler tick (default: 24576)"));
            s.push_str(&flag("--plain, --no-tui", "Disable full-screen live chart HUD and print scrolling logs"));
            s.push('\n');
            s.push_str(&format!("  {} {}\n", st.magenta_bold("◢"), st.indigo_bold("SPECULATION & CACHES")));
            s.push_str(&flag("--draft <DIR>", "DFlash2 draft model directory for speculative decoding"));
            s.push_str(&flag("--draft-format <FMT>", "Draft quantization: mxfp4 (default), int4, int8, mxfp8, bf16"));
            s.push_str(&flag("--draft-clip <auto|0..1>", "Adaptive Dinkelbach depth (auto) or fixed probability clip"));
            s.push_str(&flag("--lookahead <N>", "Max draft window (0..15)"));
            s.push_str(&flag("--shared-cache-mib <MIB>", "Shared GPU weight cache budget (default: auto)"));
            s.push_str(&flag("--expert-cache-mib <MIB>", "Bounded MoE expert cache budget (default: auto)"));
            s.push_str(&flag("--kv-cache <fp16|fp32>", "GQA KV cache precision (default: fp16)"));
            s.push_str(&flag("--prefix-cache-entries <N>", "Warm GPU prefix-cache slots (default: 4, 0 disables)"));
            s.push_str(&flag("--thinking <LEVEL>", "Default reasoning effort: off, low, high, xhigh (default: high)"));
            s.push('\n');
            s.push_str(&format!("  {} {}\n", st.magenta_bold("◢"), st.indigo_bold("ENDPOINTS")));
            s.push_str("    OpenAI:     POST /v1/chat/completions • POST /v1/completions • GET /v1/models\n");
            s.push_str("    Anthropic:  POST /v1/messages • POST /v1/messages/count_tokens\n");
            s.push_str("    Telemetry:  GET /health\n\n");
        }
        "chat" => {
            s.push_str(&format!(
                "  {} {} {}\n\n",
                st.white_bold("Usage:"),
                st.cyan_bold("inferrax chat"),
                st.muted("<MODEL_DIR> [options]")
            ));
            s.push_str(&format!("  {} {}\n", st.magenta_bold("◢"), st.indigo_bold("OPTIONS")));
            s.push_str(&flag("--draft <DIR>", "DFlash2 draft model directory for 2x+ faster streaming"));
            s.push_str(&flag("--lora <DIR>", "PEFT LoRA adapter directory (2D dense + 3D MoE expert adapters)"));
            s.push_str(&flag("--quant, --model-format <FMT>", "Target weight format: native, nvfp4, mxfp4, int4-row, int8-row, mxfp8, nvfp8, int4, int8, fp16, bf16"));
            s.push_str(&flag("--act-quant <MODE>", "Activation quant: auto (default), int8, fp8, mxfp4, off"));
            s.push_str(&flag("--draft-format <FMT>", "Draft format: mxfp4 (default), int4, int8, mxfp8, bf16"));
            s.push_str(&flag("--draft-clip <auto|0..1>", "Adaptive depth control (default: auto)"));
            s.push_str(&flag("--thinking <LEVEL>", "Initial reasoning effort: off, low, high, xhigh (default: high)"));
            s.push_str(&flag("--system <PROMPT>", "Optional system instruction"));
            s.push_str(&flag("--max-model-len <N>", "Max context length (default: 32768 for Qwen4/Mistral5)"));
            s.push_str(&flag("--max-tokens <N>", "Max generated tokens per turn (default: 2048)"));
            s.push_str(&flag("--shared-cache-mib <MIB>", "Shared GPU weight cache (default: auto)"));
            s.push_str(&flag("--expert-cache-mib <MIB>", "MoE expert cache budget (default: auto)"));
            s.push_str(&flag("--kv-cache <fp16|fp32>", "GQA KV cache precision (default: fp16)"));
            s.push('\n');
            s.push_str(&format!("  {} {}\n", st.magenta_bold("◢"), st.indigo_bold("SLASH COMMANDS IN CHAT")));
            s.push_str(&flag("/think <off|low|high|xhigh>", "Switch reasoning mode on the fly"));
            s.push_str(&flag("/clear", "Reset conversation history"));
            s.push_str(&flag("/stats", "Show live Braille throughput chart & cache/spec gauges"));
            s.push_str(&flag("/exit, /quit", "Exit chat session"));
            s.push('\n');
        }
        _ => {
            print_help(false);
            return;
        }
    }
    print!("{s}");
}

/// Live one-line server access log entry (used in `--plain` / non-TTY mode).
pub struct RequestLog<'a> {
    pub method: &'a str,
    pub path: &'a str,
    pub status: u16,
    pub stream: bool,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub miss_lcp: usize,
    pub miss_cached_len: usize,
    pub output_tokens: usize,
    pub elapsed_ms: f64,
    pub ttft_ms: Option<f64>,
    pub used_thinking: bool,
    pub used_tools: bool,
}

pub fn log_server_request(r: &RequestLog<'_>) {
    let st = Style::stderr();
    let ts = st.muted(&clock_hms());
    let status_s = format!("{}", r.status);
    let status_colored = if r.status < 300 {
        st.green_bold(&status_s)
    } else if r.status < 500 {
        st.amber_bold(&status_s)
    } else {
        st.red_bold(&status_s)
    };
    let tok_s = compute_tok_s(r.output_tokens, r.elapsed_ms, r.ttft_ms);

    let cache_part = if r.cached_tokens > 0 {
        format!(
            " {}",
            st.green(&format!("({} cached)", r.cached_tokens))
        )
    } else if r.miss_cached_len > 0 && r.miss_lcp > 0 {
        format!(
            " {}",
            st.muted(&format!("(miss@{}/{})", r.miss_lcp, r.miss_cached_len))
        )
    } else {
        String::new()
    };

    let mut badges = String::new();
    if r.stream {
        badges.push_str(&format!(" {}", st.muted("sse")));
    }
    if r.cached_tokens > 0 {
        badges.push_str(&format!(" {}", st.green_bold("⚡cache")));
    }
    if r.used_thinking {
        badges.push_str(&format!(" {}", st.indigo("◈think")));
    }
    if r.used_tools {
        badges.push_str(&format!(" {}", st.amber("⚙tool")));
    }

    let speed = if tok_s > 0.0 {
        st.cyan_bold(&format!("{tok_s:6.1} tok/s"))
    } else {
        st.muted("     - tok/s")
    };
    let latency = if let Some(ttft) = r.ttft_ms {
        st.muted(&format!("ttft {:4.0}ms  total {:5.0}ms", ttft, r.elapsed_ms))
    } else {
        st.muted(&format!("total {:5.0}ms", r.elapsed_ms))
    };

    eprintln!(
        "  {ts}  {status_colored}  {} {:<22}  {:>4} in{cache_part} {} {:>4} out   {speed}   {latency}{badges}",
        st.white_bold(r.method),
        r.path,
        r.prompt_tokens,
        st.magenta("→"),
        r.output_tokens,
    );
}

/// Compute decode throughput (tok/s) excluding TTFT when `output_tokens > 1`.
pub fn compute_tok_s(output_tokens: usize, elapsed_ms: f64, ttft_ms: Option<f64>) -> f64 {
    if output_tokens == 0 || elapsed_ms <= 0.0 {
        return 0.0;
    }
    let decode_ms = match ttft_ms {
        Some(ttft) if output_tokens > 1 && elapsed_ms > ttft => elapsed_ms - ttft,
        _ => elapsed_ms,
    };
    let n = if ttft_ms.is_some() && output_tokens > 1 {
        (output_tokens - 1) as f64
    } else {
        output_tokens as f64
    };
    n / (decode_ms / 1000.0).max(1e-6)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_style(color: bool, truecolor: bool) -> Style {
        Style {
            color,
            truecolor,
            tty: color,
        }
    }

    #[test]
    fn braille_chart_renders_exact_rows_and_valid_braille_glyphs() {
        let st = test_style(true, true);
        let samples = vec![12.0, 48.0, 95.0, 142.0, 171.5, 165.0, 175.0, 130.0, 180.0];
        let rows = render_braille_chart(st, &samples, 44, 5, ChartTheme::CyberVelocity, "tok/s", true);
        assert_eq!(rows.len(), 5);
        for row in &rows {
            assert!(visible_len(row) <= 44, "row exceeded width: {}", visible_len(row));
        }
        // Must contain actual Unicode Braille characters (U+2800..U+28FF)
        let has_braille = rows
            .iter()
            .any(|r| r.chars().any(|c| ('\u{2800}'..='\u{28FF}').contains(&c)));
        assert!(has_braille, "expected braille waveform glyphs");
    }

    #[test]
    fn truncate_ansi_and_fit_ansi_never_exceed_width() {
        let st = test_style(true, true);
        let s = format!("{} {} {}", st.cyan_bold("INFERRAX"), st.magenta_bold("CYBERPUNK"), st.green("1234567890"));
        assert_eq!(visible_len(&fit_ansi(&s, 14)), 14);
        assert_eq!(visible_len(&fit_ansi(&s, 40)), 40);
        assert!(visible_len(&truncate_ansi(&s, 10)) <= 10);
    }

    #[test]
    fn dashboard_frame_fits_narrow_and_wide_terminals_cleanly() {
        let meta = DashboardMeta {
            addr: "127.0.0.1:8085".into(),
            model_name: "Mistral-Large-5-95B-A7B".into(),
            template: "mistral".into(),
            thinking: "high".into(),
            weights_fmt: "mxfp4".into(),
            act_quant: "auto".into(),
            max_model_len: 131_072,
            concurrency: 4,
            token_budget: 24576,
            spec_label: "MTP d=4".into(),
            kv_fmt: "fp16".into(),
            expert_budget_bytes: 16usize << 30,
            total_ram_bytes: 64u64 << 30,
        };
        let mut state = DashboardState::new();
        let sample = DashboardSample {
            active_requests: 1,
            total_requests: 5,
            total_tokens_generated: 1200,
            prefix_capacity: 4,
            prefix_entries: 3,
            prefix_hits: 3,
            prefix_misses: 2,
            prefix_cached_tokens: 82_000,
            draft_verified: 400,
            draft_accepted: 320,
            draft_replayed: 0,
            expert_resident_bytes: 12usize << 30,
            expert_hits: 950,
            expert_misses: 50,
            shared_cache_bytes: 2300 << 20,
            phys_footprint_bytes: 28u64 << 30,
            phys_footprint_peak_bytes: 29u64 << 30,
            metal_allocated_bytes: 22u64 << 30,
            in_flight: vec![LiveReqView {
                method: "POST".into(),
                path: "/v1/chat/completions".into(),
                stream: true,
                prompt_tokens: 37292,
                cached_tokens: 36800,
                output_tokens: 142,
                elapsed_ms: 1900.0,
                ttft_ms: Some(420.0),
                live_tok_s: 95.8,
            }],
            recent: vec![CompletedReqView {
                clock: "20:10:01".into(),
                method: "POST".into(),
                path: "/v1/chat/completions".into(),
                status: 200,
                stream: true,
                prompt_tokens: 17304,
                cached_tokens: 17200,
                miss_lcp: 0,
                miss_cached_len: 0,
                output_tokens: 322,
                elapsed_ms: 2800.0,
                ttft_ms: Some(510.0),
                tok_s: 140.2,
                used_thinking: true,
                used_tools: true,
            }],
        };
        for _ in 0..8 {
            state.push_sample(&sample);
        }
        for &(cols, rows) in &[(80usize, 24usize), (118, 34), (160, 44)] {
            for &tc in &[false, true] {
                let st = test_style(true, tc);
                let frame = state.render_frame(st, &meta, &sample, cols, rows);
                let lines: Vec<&str> = frame.split('\n').collect();
                assert!(
                    lines.len() <= rows,
                    "frame rows {} exceeded terminal height {} at {}x{}",
                    lines.len(),
                    rows,
                    cols,
                    rows
                );
                for (i, line) in lines.iter().enumerate() {
                    let vis = visible_len(line);
                    assert!(
                        vis <= cols,
                        "line {i} vis={vis} exceeded cols={cols} at {}x{}",
                        cols,
                        rows
                    );
                }
            }
        }
    }
}
