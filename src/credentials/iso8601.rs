//! UTC timestamps in AWS credential responses and SSO cache files.

use crate::sigv4::format_amz_date;

/// Pure-Rust RFC-3339 / ISO-8601 UTC timestamp parser returning Unix epoch milliseconds.
#[expect(
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "the time of day is at most 86_400 and `secs_utc` is checked non-negative"
)]
pub fn parse_iso8601_utc_ms(raw: &str) -> Option<u64> {
    let text = raw.trim();
    if text.is_empty() {
        return None;
    }
    // Accept plain numeric Unix timestamps (seconds or ms) if returned by external tools.
    if text.bytes().all(|byte| byte.is_ascii_digit()) {
        let num = text.parse::<u64>().ok()?;
        return Some(if num > 10_000_000_000 {
            num
        } else {
            num.saturating_mul(1_000)
        });
    }

    // Expected minimum: YYYY-MM-DDTHH:MM:SSZ (20 chars)
    if text.len() < 20 {
        return None;
    }
    let &[
        _,
        _,
        _,
        _,
        b'-',
        _,
        _,
        b'-',
        _,
        _,
        b'T' | b't' | b' ',
        _,
        _,
        b':',
        _,
        _,
        b':',
        ..,
    ] = text.as_bytes()
    else {
        return None;
    };

    let year: i64 = text.get(0..4)?.parse().ok()?;
    let month: u32 = text.get(5..7)?.parse().ok()?;
    let day: u32 = text.get(8..10)?.parse().ok()?;
    let hour: u64 = text.get(11..13)?.parse().ok()?;
    let minute: u64 = text.get(14..16)?.parse().ok()?;
    let second: u64 = text.get(17..19)?.parse().ok()?;

    if !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
        || hour > 23
        || minute > 59
        || second > 60
    {
        return None;
    }

    let mut rest = text.get(19..)?;
    let mut millis: u64 = 0;
    if let Some(after_dot) = rest.strip_prefix('.') {
        let frac_len = after_dot.bytes().take_while(u8::is_ascii_digit).count();
        if frac_len == 0 {
            return None;
        }
        let (frac_str, tail) = after_dot.split_at_checked(frac_len)?;
        let mut scaled = String::with_capacity(3);
        for ch in frac_str.chars().take(3) {
            scaled.push(ch);
        }
        while scaled.len() < 3 {
            scaled.push('0');
        }
        millis = scaled.parse().ok()?;
        rest = tail;
    }

    let offset_secs: i64 = if rest.eq_ignore_ascii_case("Z") {
        0
    } else if let &[sign_byte @ (b'+' | b'-'), _, _, b':', _, _] = rest.as_bytes() {
        let sign: i64 = if sign_byte == b'+' { 1 } else { -1 };
        let oh: i64 = rest.get(1..3)?.parse().ok()?;
        let om: i64 = rest.get(4..6)?.parse().ok()?;
        if oh > 23 || om > 59 {
            return None;
        }
        sign * (oh * 3_600 + om * 60)
    } else if let &[sign_byte @ (b'+' | b'-'), _, _, _, _] = rest.as_bytes() {
        let sign: i64 = if sign_byte == b'+' { 1 } else { -1 };
        let oh: i64 = rest.get(1..3)?.parse().ok()?;
        let om: i64 = rest.get(3..5)?.parse().ok()?;
        if oh > 23 || om > 59 {
            return None;
        }
        sign * (oh * 3_600 + om * 60)
    } else {
        return None;
    };

    let days = days_from_civil(year, month, day);
    let secs_utc = days
        .checked_mul(86_400)?
        .checked_add((hour * 3_600 + minute * 60 + second) as i64)?
        .checked_sub(offset_secs)?;
    if secs_utc < 0 {
        return None;
    }
    let ms = (secs_utc as u64).checked_mul(1_000)?.checked_add(millis)?;
    Some(ms)
}

/// Howard Hinnant's `days_from_civil` (days since 1970-01-01 in proleptic Gregorian calendar).
#[expect(
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "`yoe` is in 0..=399 and `doe` in 0..=146_096"
)]
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = year - i64::from(month <= 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let month_number = u64::from(month);
    let doy =
        (153 * (if month_number > 2 {
            month_number - 3
        } else {
            month_number + 9
        }) + 2)
            / 5
            + u64::from(day)
            - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + (doe as i64) - 719_468
}

#[expect(
    clippy::string_slice,
    reason = "`format_amz_date` returns at least 16 ASCII bytes"
)]
pub(super) fn format_iso8601_utc(unix_secs: u64) -> String {
    let (long_date, _) = format_amz_date(unix_secs);
    // Convert YYYYMMDDTHHMMSSZ -> YYYY-MM-DDTHH:MM:SSZ
    format!(
        "{}-{}-{}T{}:{}:{}Z",
        &long_date[0..4],
        &long_date[4..6],
        &long_date[6..8],
        &long_date[9..11],
        &long_date[11..13],
        &long_date[13..15],
    )
}
