# Python Quick Reference Notes

## Functions

A function is a reusable block of code that performs a specific task.

```python
def greet(name):
    return f"Hello, {name}!"
```

Use `*args` for variable positional arguments and `**kwargs` for variable keyword arguments.

## List Comprehensions

List comprehensions are a concise way to create lists.

```python
squares = [x**2 for x in range(10)]
even_squares = [x**2 for x in range(10) if x % 2 == 0]
```

## Decorators

A decorator wraps a function to modify its behavior without changing its source code.

```python
def my_decorator(func):
    def wrapper(*args, **kwargs):
        print("Before the function")
        result = func(*args, **kwargs)
        print("After the function")
        return result
    return wrapper

@my_decorator
def say_hello():
    print("Hello!")
```

## Classes and OOP

```python
class Animal:
    def __init__(self, name):
        self.name = name

    def speak(self):
        raise NotImplementedError

class Dog(Animal):
    def speak(self):
        return f"{self.name} says Woof!"
```

## Error Handling

```python
try:
    result = 10 / 0
except ZeroDivisionError as e:
    print(f"Error: {e}")
finally:
    print("This always runs")
```

## File I/O

```python
# Reading a file
with open("file.txt", "r") as f:
    content = f.read()

# Writing a file
with open("output.txt", "w") as f:
    f.write("Hello, World!")
```

## Generators

Generators produce items one at a time using `yield`, saving memory.

```python
def count_up(n):
    for i in range(n):
        yield i

for num in count_up(5):
    print(num)
```
