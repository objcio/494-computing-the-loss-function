import Testing
import Foundation
@testable import Micrograd

@Test func example() async throws {
    let w0: Constant = -2
    let i0: Constant = 3
    let b: Constant = 2
    let w0i0 = w0 * i0
    let exp = w0i0 + b
    #expect(exp.value == -4)

    // d_exp wrt w0 = i0

    // d_exp wrt w0 = d_exp wrt w0i0 * d_w0i0 wrt w0
    //              = w0i0.gradient * d_w0i0 wrt w0
    //              = w0io.gradient * i0

    // d_exp wrt i0 = w0io.gradient * w0

    // d_exp wrt b = d_exp wrt d_exp * d_exp wrt b
    //             = exp.gradient * 1

    exp.gradient = 1
    exp.backprop()
    #expect(b.gradient == exp.gradient)
    #expect(w0i0.gradient == exp.gradient)
    #expect(w0.gradient == w0i0.gradient * i0.value)
    #expect(i0.gradient == w0i0.gradient * w0.value)
    print(w0.gradient)
}

@Test func broken0() async throws {
    let c = Constant(3)
    let exp = c * c
    exp.gradient = 1
    exp.backprop()
    #expect(c.gradient == 6)

    exp.resetGradient()
    exp.gradient = 1
    exp.backprop()
    #expect(c.gradient == 6)
}

/*

 # create the dataset
 xs, ys = [], []
 for w in words:
   chs = ['.'] + list(w) + ['.']
   for ch1, ch2 in zip(chs, chs[1:]):
     ix1 = stoi[ch1]
     ix2 = stoi[ch2]
     xs.append(ix1)
     ys.append(ix2)
 xs = torch.tensor(xs)
 ys = torch.tensor(ys)
 num = xs.nelement()
 print('number of examples: ', num)

 # initialize the 'network'
 g = torch.Generator().manual_seed(2147483647)
 W = torch.randn((27, 27), generator=g, requires_grad=True)
 number of examples:  228146
 # gradient descent
 for k in range(1):

   # forward pass
   xenc = F.one_hot(xs, num_classes=27).float() # input to the network: one-hot encoding
   logits = xenc @ W # predict log-counts
   counts = logits.exp() # counts, equivalent to N
   probs = counts / counts.sum(1, keepdims=True) # probabilities for next character
   loss = -probs[torch.arange(num), ys].log().mean() + 0.01*(W**2).mean()
   print(loss.item())

   # backward pass
   W.grad = None # set to zero the gradient
   loss.backward()

   # update
   W.data += -50 * W.grad
 */

@Test func digrams() async throws {
    let url = Bundle.module.url(forResource: "names", withExtension: "txt")!
    let names = try String(contentsOf: url, encoding: .utf8).split(separator: "\n").prefix(100)
    let vocab = Array(".") + Set(names.flatMap { $0 }).sorted()
    let charToInt: (Character) -> Int = { vocab.firstIndex(of: $0)! }
    var xs: [Int] = []
    var ys: [Int] = []
    for name in names {
        let word = ".\(name)."
        for (l,r) in zip(word, word.dropFirst()) {
            xs.append(charToInt(l))
            ys.append(charToInt(r))
        }
    }
    let xenc: Matrix<Double> = Matrix(storage: xs.flatMap { x in
        var v = Array(repeating: Double(0), count: vocab.count)
        v[x] = 1
        return v
    }, columns: vocab.count, rows: xs.count)
    let weights = Array(repeating: 0, count: vocab.count * vocab.count).map { _ in Double.random(in: 0...1) }
    let w = Matrix(storage: weights, columns: vocab.count, rows: vocab.count)
    let logits = xenc * w
    let counts = logits.map(Foundation.exp)
    let totals = (0..<counts.rows).map { row in
        counts[row: row].reduce(0, +)
    }
    let probs = Matrix(storage: (0..<counts.rows).flatMap { row in
        Array(counts[row: row].map { $0 / totals[row] })
    }, columns: counts.columns, rows: counts.rows)
    let loss = -(0..<probs.rows).map { row in
        log(probs[row: row, column: ys[row]])
    }.mean()
    print(loss)
}

extension Array where Element == Double {
    func mean() -> Double {
        reduce(0, +) / Double(count)
    }
}

struct Matrix<A> {
    var storage: [A]
    var columns: Int
    var rows: Int { storage.count / columns }

    init(storage: [A], columns: Int, rows: Int) {
        self.storage = storage
        self.columns = columns
        assert(storage.count == columns * rows)
    }

    subscript(row row: Int, column column: Int) -> A {
        storage[row * columns + column]
    }

    subscript(row row: Int) -> Vector<A> {
        Vector(base: self, kind: .row(row))
    }
    subscript(column column: Int) -> Vector<A> {
        Vector(base: self, kind: .column(column))
    }

    func map<B>(_ transform: (A) -> B) -> Matrix<B> {
        return Matrix<B>(storage: storage.map(transform), columns: columns, rows: rows)
    }
}

struct Vector<A>: Collection {
    var base: Matrix<A>
    var kind: Kind
    enum Kind {
        case row(Int)
        case column(Int)
    }


    var count: Int {
        switch kind {
        case .column: base.rows
        case .row: base.columns
        }
    }

    var startIndex: Int { 0 }
    var endIndex: Int { count }

    subscript(position: Int) -> A {
        switch kind {
        case .column(let c): base[row: position, column: c]
        case .row(let r): base[row: r, column: position]
        }
    }

    func index(after i: Int) -> Int {
        i + 1
    }
}

func *<A: Numeric>(lhs: Vector<A>, rhs: Vector<A>) -> A {
    assert(lhs.count == rhs.count)
    return zip(lhs, rhs).map { $0 + $1 }.reduce(0, +)
}

func *<A: Numeric>(lhs: Matrix<A>, rhs: Matrix<A>) -> Matrix<A> {
    assert(lhs.columns == rhs.rows)
    var result: [A] = []
    for row in 0..<lhs.rows {
        for column in 0..<rhs.columns {
            result.append(lhs[row: row] * rhs[column: column])
        }
    }
    return Matrix(storage: result, columns: rhs.columns, rows: lhs.rows)
}
