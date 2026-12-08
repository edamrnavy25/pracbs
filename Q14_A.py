"""
Q.14 (A): Write a Python program to check whether a number is a Perfect Number.
Display all perfect numbers between 1 and 1000.
"""


def is_perfect(num: int) -> bool:
    """Return True if num equals the sum of its proper positive divisors."""
    if num <= 1:
        return False
    divisor_sum = 1
    i = 2
    while i * i <= num:
        if num % i == 0:
            divisor_sum += i
            other = num // i
            if other != i:
                divisor_sum += other
        i += 1
    return divisor_sum == num


def perfect_numbers_up_to(limit: int = 1000) -> list[int]:
    """Return all perfect numbers between 1 and limit (inclusive)."""
    return [n for n in range(1, limit + 1) if is_perfect(n)]


def main():
    print("=== Perfect Number Checker & 1-1000 Display ===")
    num = int(input("Enter a number to check if it is a Perfect Number: "))
    if is_perfect(num):
        print(f"{num} is a PERFECT number.")
    else:
        print(f"{num} is NOT a perfect number.")

    perfects = perfect_numbers_up_to(1000)
    print("\nAll Perfect Numbers between 1 and 1000:")
    print(perfects)


if __name__ == "__main__":
    main()
