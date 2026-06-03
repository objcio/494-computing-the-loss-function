// Building Micrograd https://www.youtube.com/watch?v=VMj-3S1tku0
// https://github.com/karpathy/micrograd

// w0*i0 + b

class Value {
    var value: Double
    var gradient: Double = 0
    init(_ value: Double) {
        self.value = value
    }

    func backprop() { }
    func resetGradient() {
        gradient = 0
    }
}

class Constant: Value, ExpressibleByIntegerLiteral, ExpressibleByFloatLiteral {

    required init(floatLiteral value: Double) {
        super.init(value)
    }

    required init(integerLiteral value: Double) {
        super.init(value)
    }
}

func +(lhs: Value, rhs: Value) -> Value {
    Add(left: lhs, right: rhs)
}

func *(lhs: Value, rhs: Value) -> Value {
    Mul(left: lhs, right: rhs)
}


class Mul: Value {
    let left: Value
    let right: Value
    init(left: Value, right: Value) {
        self.left = left
        self.right = right
        super.init(left.value * right.value)
    }
    
    override func backprop() {
        left.gradient += gradient * right.value
        right.gradient += gradient * left.value
        left.backprop()
        right.backprop()
    }

    override func resetGradient() {
        gradient = 0
        left.resetGradient()
        right.resetGradient()
    }
}

class Add: Value {
    let left: Value
    let right: Value
    init(left: Value, right: Value) {
        self.left = left
        self.right = right
        super.init(left.value + right.value)
    }

    override func backprop() {
        left.gradient = gradient
        right.gradient = gradient
        left.backprop()
        right.backprop()
    }

    override func resetGradient() {
        gradient = 0
        left.resetGradient()
        right.resetGradient()
    }
}
