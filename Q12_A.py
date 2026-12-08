"""
Q.12 (A): Write a Python program using a function to accept a number and check
whether it is prime or not. Then display all prime numbers between 1 and n.
"""

import math


def is_prime(num: int) -> bool:
    """Return True if num is a prime number, False otherwise."""
    if num <= 1:
        return False
    if num == 2:
        return True
    if num % 2 == 0:
        return False
    for i in range(3, int(math.isqrt(num)) + 1, 2):
        if num % i == 0:
            return False
    return True


def primes_up_to(n: int) -> list[int]:
    """Return a list of all prime numbers between 1 and n (inclusive)."""
    return [x for x in range(2, n + 1) if is_prime(x)]


def main():
    print("=== Prime Number Checker & Range Generator ===")
    num = int(input("Enter a number to check if it is prime: "))
    if is_prime(num):
        print(f"{num} is a PRIME number.")
    else:
        print(f"{num} is NOT a prime number.")

    n = int(input("\nEnter upper limit n to display all primes between 1 and n: "))
    primes = primes_up_to(n)
    print(f"Prime numbers between 1 and {n} ({len(primes)} found):")
    print(primes)


if __name__ == "__main__":
    main()
