def add(a, b):
    return a + b

def factorial(n):
    if n <= 1:
        return 1
    return n * factorial(n - 1)

class Counter:
    def __init__(self):
        self.value = 0

    def inc(self):
        self.value += 1
        return self.value
