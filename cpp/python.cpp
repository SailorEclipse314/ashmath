// The module ashmath._native.

#include <thread>

#include "parallel.hpp"
#include "python.hpp"

namespace ash {

bool add_type(PyObject* module, const char* name, PyType_Spec* spec, PyTypeObject** type) {
    PyObject* made = PyType_FromSpec(spec);
    if (!made) return false;
    *type = reinterpret_cast<PyTypeObject*>(made);
    Py_INCREF(made);   // one reference for *type, one for the module
    if (PyModule_AddObject(module, name, made) == 0) return true;
    Py_DECREF(made);
    return false;
}

bool add_functions(PyObject* module, PyMethodDef* methods) {
    return PyModule_AddFunctions(module, methods) == 0;
}

}  // namespace ash

static PyModuleDef definition = {PyModuleDef_HEAD_INIT, "ashmath._native",
                                 "The compiled core of ashmath.", -1, nullptr,
                                 nullptr, nullptr, nullptr, nullptr};

PyMODINIT_FUNC PyInit__native() {
    // Only the main thread may ask Python about Ctrl-C.
    static const std::thread::id main_thread = std::this_thread::get_id();
    ash::check_interrupt = [] {
        if (std::this_thread::get_id() == main_thread && PyErr_CheckSignals())
            throw ash::PythonError();
    };
    PyObject* module = PyModule_Create(&definition);
    if (module && !(ash::add_bigint(module) && ash::add_number(module) &&
                    ash::add_interval(module) && ash::add_formula(module) &&
                    ash::add_matrix(module) && ash::add_floats(module) &&
                    ash::add_primes(module) && ash::add_special(module) &&
                    ash::add_zeros(module) && ash::add_analytic(module) &&
                    ash::add_polynomial(module) && ash::add_algebra(module) &&
                    ash::add_plot(module) && ash::add_simulations(module) &&
                    ash::add_tape(module) && ash::add_arrays(module) &&
                    ash::add_float_math(module) && ash::add_random(module) &&
                    ash::add_waves(module) && ash::add_chemistry(module) &&
                    ash::add_determinants(module))) {
        Py_DECREF(module);
        return nullptr;
    }
    return module;
}
