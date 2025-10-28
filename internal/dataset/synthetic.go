package dataset

import (
    "math/rand"
    "time"
)

// Sample — один объект: признаки и метка {-1, +1}
type Sample struct {
    X []float64
    Y int
}

// DataSet — набор данных задачи
type DataSet struct {
    Name  string
    Color string
    Dim   int
    Data  []Sample
}

// NewLinearTask генерирует линейно разделимые данные в R^dim
// Гиперплоскость: dot(w, x) + b > 0 => класс +1, иначе -1
func NewLinearTask(name, color string, dim, n int, seed int64, w []float64, b float64, noise float64) DataSet {
    if seed == 0 {
        seed = time.Now().UnixNano()
    }
    r := rand.New(rand.NewSource(seed))
    data := make([]Sample, 0, n)
    for i := 0; i < n; i++ {
        x := make([]float64, dim)
        for d := 0; d < dim; d++ {
            // генерация из N(0,1)
            x[d] = r.NormFloat64()
            // небольшой шум
            x[d] += noise * r.NormFloat64()
        }
        // вычисление гиперплоскости
        var s float64 = b
        for d := 0; d < dim; d++ {
            s += w[d] * x[d]
        }
        y := -1
        if s > 0 {
            y = +1
        }
        data = append(data, Sample{X: x, Y: y})
    }
    return DataSet{Name: name, Color: color, Dim: dim, Data: data}
}

// Split разделяет датасет на train/test
func (ds DataSet) Split(trainFrac float64) (train, test DataSet) {
    n := len(ds.Data)
    k := int(trainFrac * float64(n))
    if k <= 0 {
        k = n
    }
    train = DataSet{Name: ds.Name, Color: ds.Color, Dim: ds.Dim, Data: append([]Sample(nil), ds.Data[:k]...)}
    test = DataSet{Name: ds.Name, Color: ds.Color, Dim: ds.Dim, Data: append([]Sample(nil), ds.Data[k:]...)}
    return
}