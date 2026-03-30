import argparse
import csv
from datetime import datetime
from pathlib import Path


def try_parse_timestamp(value: str) -> str:
    value = (value or "").strip()
    if not value:
        return value
    patterns = [
        "%Y-%m-%d-%H-%M-%S",
        "%Y/%m/%d-%H-%M-%S",
        "%Y-%m-%d %H:%M:%S",
        "%Y/%m/%d %H:%M:%S",
    ]
    for fmt in patterns:
        try:
            dt = datetime.strptime(value, fmt)
            return dt.strftime("%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
    return value


def preprocess_csv(input_path: Path, output_path: Path, encoding: str = "utf-8-sig") -> None:
    with input_path.open("r", encoding=encoding, newline="") as f:
        reader = csv.reader(f)
        rows = list(reader)

    if not rows:
        raise ValueError("Input CSV is empty.")

    header = rows[0]
    data_rows = rows[1:]
    if len(header) < 4:
        raise ValueError("Input CSV has fewer than 4 columns, cannot drop first 3 columns.")

    # Drop the first three columns exactly as requested.
    kept_header = header[3:]

    # Rename mapping for columns after dropping the first three.
    # Expected source columns:
    # 有功功率(kW), 无功功率(kVar), 瞬时风速(m/s), 30秒平均风速(m/s), 10min滑动平均风速(m/s), 舱外温度(℃), timeStamp
    rename_map = {
        "有功功率(kW)": "active_power_kw",
        "无功功率(kVar)": "reactive_power_kvar",
        "瞬时风速(m/s)": "instant_wind_speed_mps",
        "30秒平均风速(m/s)": "avg_wind_speed_30s_mps",
        "10min滑动平均风速(m/s)": "avg_wind_speed_10min_mps",
        "舱外温度(℃)": "outside_temperature_c",
        "timeStamp": "date",
    }

    new_header = []
    for i, col in enumerate(kept_header):
        if col in rename_map:
            new_header.append(rename_map[col])
        else:
            # Index-based fallback to keep the script robust.
            fallback = [
                "active_power_kw",
                "reactive_power_kvar",
                "instant_wind_speed_mps",
                "avg_wind_speed_30s_mps",
                "avg_wind_speed_10min_mps",
                "outside_temperature_c",
                "date",
            ]
            if i < len(fallback):
                new_header.append(fallback[i])
            else:
                new_header.append(f"feature_{i}")

    # Transform rows: drop first 3 columns and normalize date format.
    new_rows = [new_header]
    for row in data_rows:
        if len(row) < 4:
            continue
        kept = row[3:]
        if len(kept) >= 1:
            date_col_idx = len(new_header) - 1 if "date" in new_header else None
            if date_col_idx is not None and date_col_idx < len(kept):
                kept[date_col_idx] = try_parse_timestamp(kept[date_col_idx])
        new_rows.append(kept)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(new_rows)


def parse_args():
    parser = argparse.ArgumentParser(description="Preprocess wind farm CSV for scenario generation.")
    parser.add_argument(
        "--input",
        type=str,
        default="dataset/P1ending_cleaned.csv",
        help="Input raw CSV path",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="dataset/P1ending_cleaned_en.csv",
        help="Output processed CSV path",
    )
    parser.add_argument(
        "--encoding",
        type=str,
        default="utf-8-sig",
        help="Input CSV encoding (default: utf-8-sig)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    preprocess_csv(input_path, output_path, args.encoding)
    print(f"Done. Output saved to: {output_path}")


if __name__ == "__main__":
    main()
