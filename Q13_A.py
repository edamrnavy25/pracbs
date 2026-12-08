"""
Q.13 (A): Write a Python program to accept a number and check whether it is an
Armstrong number. Also display all Armstrong numbers within a given range.
"""


def is_armstrong(num: int) -> bool:
    """Return True if num is an Armstrong number (sum of digits^len == num)."""
    if num < 0:
        return False
    digits = str(num)
    power = len(digits)
    return sum(int(d) ** power for d in digits) == num


def armstrong_in_range(start: int, end: int) -> list[int]:
    """Return all Armstrong numbers in the inclusive range [start, end]."""
    return [n for n in range(max(0, start), end + 1) if is_armstrong(n)]


def main():
    print("=== Armstrong Number Checker & Range Generator ===")
    num = int(input("Enter a number to check if it is an Armstrong number: "))
    if is_armstrong(num):
        print(f"{num} is an ARMSTRONG number.")
    else:
        print(f"{num} is NOT an Armstrong number.")

    start = int(input("\nEnter range start: "))
    end = int(input("Enter range end: "))
    if start > end:
        start, end = end, start
    results = armstrong_in_range(start, end)
    print(f"Armstrong numbers between {start} and {end}:")
    print(results)


if __name__ == "__main__":
    main()
