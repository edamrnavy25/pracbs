"""
Q.11 (A): Write a Python program using user-defined functions to perform
addition, subtraction, multiplication, and division of two numbers.
"""


def add(a: float, b: float) -> float:
    """Return the sum of two numbers."""
    return a + b


def subtract(a: float, b: float) -> float:
    """Return the difference (a - b) of two numbers."""
    return a - b


def multiply(a: float, b: float) -> float:
    """Return the product of two numbers."""
    return a * b


def divide(a: float, b: float):
    """Return the quotient (a / b), or None if divisor is zero."""
    if b == 0:
        return None
    return a / b


def main():
    print("=== Arithmetic Operations Using User-Defined Functions ===")
    num1 = float(input("Enter first number: "))
    num2 = float(input("Enter second number: "))

    print(f"\nAddition       : {num1} + {num2} = {add(num1, num2)}")
    print(f"Subtraction    : {num1} - {num2} = {subtract(num1, num2)}")
    print(f"Multiplication : {num1} * {num2} = {multiply(num1, num2)}")

    quotient = divide(num1, num2)
    if quotient is None:
        print("Division       : Undefined (cannot divide by zero)")
    else:
        print(f"Division       : {num1} / {num2} = {quotient:.4f}")


if __name__ == "__main__":
    main()
