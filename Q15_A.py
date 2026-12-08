"""
Q.15 (A): Write a Python program to accept a list of numbers and create a
dictionary showing the frequency of each number.
"""


def count_frequencies(numbers: list) -> dict:
    """Return a dictionary mapping each number to its frequency count."""
    freq = {}
    for num in numbers:
        freq[num] = freq.get(num, 0) + 1
    return freq


def parse_number_list(raw: str) -> list:
    """Parse space- or comma-separated numbers into ints (or floats if needed)."""
    tokens = raw.replace(",", " ").split()
    parsed = []
    for tok in tokens:
        val = float(tok)
        parsed.append(int(val) if val.is_integer() else val)
    return parsed


def main():
    print("=== Number Frequency Dictionary ===")
    raw = input("Enter a list of numbers (separated by spaces or commas): ")
    numbers = parse_number_list(raw)
    freq_dict = count_frequencies(numbers)

    print("\nInput List:", numbers)
    print("Frequency Dictionary:", freq_dict)
    print("\nDetailed Breakdown:")
    for num, count in freq_dict.items():
        print(f"  {num} -> {count} time(s)")


if __name__ == "__main__":
    main()
