"""
Simplex (tableau) con soporte Gran-M + Simplex Revisado (versión didáctica).
Requiere: numpy
"""

import numpy as np

# -----------------------
# Utilidades y conversión
# -----------------------

def to_standard_form(A, b, c, senses, objective='max'):
    """
    Convierte un problema dado a forma aumentada/estándar para Simplex tabular con uso de Gran-M.
    Entradas:
      A : (m x n) matriz de coeficientes (list o np.array)
      b : (m,) vector RHS
      c : (n,) vector de costos (para variables originales)
      senses : lista de m strings, cada uno en {'<=', '>=', '='}
      objective : 'max' o 'min'
    Devuelve:
      A_std, b_std, c_std, var_names, basis_indices, artificial_indices, original_n
    Explicación de convenciones:
      - Las variables originales se indexan 0..n-1.
      - Se añaden variables de holgura (slack), exceso (surplus) y artificiales según senses.
      - Para minimización convertimos a maximización multiplicando c por -1.
    """
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float).flatten()
    c = np.array(c, dtype=float).flatten()
    m, n = A.shape

    if objective not in ('max','min'):
        raise ValueError("objective must be 'max' or 'min'")

    # si es minimización convertimos a maximización multiplicando por -1
    flip_obj = False
    if objective == 'min':
        c = -c
        flip_obj = True

    # Construimos columnas adicionales
    A_std = A.copy()
    var_names = [f"x{j+1}" for j in range(n)]
    basis = []
    artificial_idxs = []

    current_col = n
    for i in range(m):
        s = senses[i]
        if s == '<=':
            # agregar variable de holgura (slack) con coef 1 en fila i
            col = np.zeros(m)
            col[i] = 1.0
            A_std = np.column_stack((A_std, col))
            var_names.append(f"s{current_col - n + 1}")
            basis.append(current_col)
            current_col += 1
        elif s == '>=':
            # agregar variable de exceso (surplus) con coef -1 y variable artificial
            col_ex = np.zeros(m)
            col_ex[i] = -1.0
            A_std = np.column_stack((A_std, col_ex))
            var_names.append(f"e{current_col - n + 1}")
            current_col += 1

            # variable artificial
            col_art = np.zeros(m)
            col_art[i] = 1.0
            A_std = np.column_stack((A_std, col_art))
            var_names.append(f"a{current_col - n + 1}")
            basis.append(current_col)
            artificial_idxs.append(current_col)
            current_col += 1
        elif s == '=':
            # agregar variable artificial directamente
            col_art = np.zeros(m)
            col_art[i] = 1.0
            A_std = np.column_stack((A_std, col_art))
            var_names.append(f"a{current_col - n + 1}")
            basis.append(current_col)
            artificial_idxs.append(current_col)
            current_col += 1
        else:
            raise ValueError("senses entries must be one of '<=', '>=', '='")

    total_vars = A_std.shape[1]
    # costo extendido: originales + ceros para slacks/excess + (se manejará penalización M para artificiales)
    c_std = np.zeros(total_vars)
    c_std[:n] = c  # costos originales
    original_n = n

    # Aseguramos b >= 0 (si hay b_i < 0, multiplicar fila i por -1)
    for i in range(m):
        if b[i] < 0:
            b[i] *= -1
            A_std[i, :] *= -1
            # flip sense not needed porque ya se manejó

    return A_std, b, c_std, var_names, basis, artificial_idxs, original_n, flip_obj

# -----------------------
# Simplex tabular (Big-M)
# -----------------------

def simplex_tableau_bigM(A, b, c_std, var_names, basis, artificial_idxs, M=1e6, tol=1e-9, max_iter=500):
    """
    Resuelve por Simplex tabular usando la idea de Gran-M (penaliza variables artificiales con -M si max).
    Se asume que c_std corresponde a una función objetivo de maximización (si original era minimización,
    se invirtió previamente).
    Entradas:
      A : m x n
      b : m
      c_std : n (costos originales y ceros para variables agregadas)
      var_names : list nombres
      basis : lista de indices de variables básicas inicialmente (len m)
      artificial_idxs : lista indices de variables artificiales
    Retorna:
      dict con keys: status ('optimal','unbounded','infeasible','max_iter'), z, x (vector), tableau info
    """
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float).flatten()
    c = np.array(c_std, dtype=float).flatten()
    m, n = A.shape

    # Construir la tabla Simplex:
    # Renglon 0: (-zj + cj) / reduced costs ; columnas: variables 0..n-1 ; rhs en columna n
    # Pero implementaremos tabla extendida con renglones 0..m (0 = objective row)
    # Iniciamos la tabla
    # Penalización de M para artificiales: para maximización, restamos M * x_art en función objetivo
    big_M = float(M)
    cj = c.copy()
    # penalizamos: para maximización, poner coef -M en c para variables artificiales (ya que buscamos mejorar z)
    # Nota: Convención: tabla usa c_j en renglón de costos. Para maximización, reduced costs = c_j - z_j
    for idx in artificial_idxs:
        cj[idx] -= big_M  # restar M penaliza su presencia

    # Construir matriz tabla (m+1) x (n+1) ; columnas: variables 0..n-1 , RHS final
    table = np.zeros((m+1, n+1), dtype=float)

    # llenar renglones 1..m con A y b
    table[1:, :n] = A
    table[1:, n] = b

    # fila 0: colocar c_j (cj) y RHS = 0 ; pero para la rutina de reduced costs necesitaremos mantener cj aparte
    # Para simplicidad, almacenamos cj externo y calculamos reduced costs cada iteración.
    # Representamos base actual y sus costos:
    basis = list(basis)  # copia
    iter_count = 0

    def compute_reduced_costs():
        # z_j = c_B^T * B^{-1} * A_j   ; reduced = c_j - z_j
        B = table[1:, [basis]].squeeze()  # forma m x m (cada columna un vector base)
        if B.ndim == 1:
            B = B.reshape(-1,1)
        try:
            B_inv = np.linalg.inv(B)
        except np.linalg.LinAlgError:
            # base degenerada o singular; devolver reduced costs por método por renglones (usar pseudo-inverse)
            B_inv = np.linalg.pinv(B)
        cB = cj[basis]
        # z = cB^T * B_inv * A  => vector length n
        z = cB @ (B_inv @ table[1:, :n])
        reduced = cj - z
        return reduced, B_inv

    while iter_count < max_iter:
        iter_count += 1
        reduced, B_inv = compute_reduced_costs()

        # criterio de optimalidad (max): si todos reduced <= tol (no coeficiente positivo para mejorar z), optimal
        # Nota: para maximización queremos reduced_j <= 0 (no aumentar z). Usamos tolerancia
        if np.all(reduced <= tol):
            # óptimo
            # calcular solución x: x_B = B_inv * b
            x = np.zeros(n)
            xB = B_inv @ table[1:, n]
            for i, bi in enumerate(basis):
                x[bi] = xB[i]
            z = cj @ x
            # verificar si existen artificiales en base con valor significativo -> si existen y > tol => infeasible
            for ai in artificial_idxs:
                if x[ai] > tol:
                    return {'status':'infeasible','message':'artificial var positive in optimal solution','x':x,'z':z,'iterations':iter_count}
            return {'status':'optimal','x':x,'z':z,'iterations':iter_count}

        # seleccionar variable entrante: el j con reduced máximo positivo (regla Bland no implementada pero se puede usar)
        # Elegimos el índice con mayor reduced (más prometedor)
        entering_candidates = np.where(reduced > tol)[0]
        # si none, optimal (redundante)
        if entering_candidates.size == 0:
            continue
        # elegir el que maximiza reduced
        j = entering_candidates[np.argmax(reduced[entering_candidates])]

        # columna pivot (A_j)
        A_j = table[1:, j]
        # calcular direcciones: d = B_inv * A_j
        d = B_inv @ A_j

        # si todos d <= 0 => problema no acotado (unbounded)
        if np.all(d <= tol):
            return {'status':'unbounded','message':'no positive pivot entries','iterations':iter_count}

        # prueba del cociente mínimo: ratio = b_B / d_i (solo d_i > 0)
        b_B = B_inv @ table[1:, n]
        ratios = []
        for i in range(m):
            if d[i] > tol:
                ratios.append((b_B[i] / d[i], i))
        # escoger menor ratio (romper empates por primer índice)
        ratio, row_rel = min(ratios, key=lambda x: (x[0], x[1]))
        leaving_basis_idx = row_rel  # índice de fila 0..m-1
        leaving_var = basis[leaving_basis_idx]

        # actualizar base: reemplazar leaving_var por j
        basis[leaving_basis_idx] = j

        # Actualizar table (operaciones sobre renglones): hacemos pivot clásico en la tabla entera
        pivot_row = leaving_basis_idx + 1  # porque table tiene renglón 0 para objetivo
        pivot_val = table[pivot_row, j]
        if abs(pivot_val) < tol:
            # recompute pivot_val a partir de B_inv*d si pivot numericamente pequeño
            pivot_val = d[leaving_basis_idx]
            if abs(pivot_val) < tol:
                return {'status':'numerical_error','message':'pivot almost zero','iterations':iter_count}

        # normalizar fila pivote
        table[pivot_row, :] = table[pivot_row, :] / pivot_val
        # eliminar columna j en otras filas
        for r in range(m+1):
            if r == pivot_row:
                continue
            factor = table[r, j]
            table[r, :] = table[r, :] - factor * table[pivot_row, :]

        # Como actualizamos directamente la tabla, hay un leve desacoplo con B_inv computado inicialmente,
        # pero en la próxima iteración compute_reduced_costs recalculamos todo con la nueva base.
        # Esto es suficiente para una implementación didáctica.

    return {'status':'max_iter','message':'reached maximum iterations','iterations':iter_count}

# -----------------------
# Simplex revisado (básico)
# -----------------------

def revised_simplex(A, b, c, basis_indices, tol=1e-9, max_iter=500):
    """
    Implementación básica del Simplex Revisado:
      - recalcula B_inv en cada iteración (no actualizaciones rank-1 para simplicidad)
    Entradas:
      A : m x n
      b : m
      c : n (para maximización)
      basis_indices : lista inicial de m indices que forman base
    Retorna:
      dict con estado, x, z, iterations
    """
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float).flatten()
    c = np.array(c, dtype=float).flatten()
    m, n = A.shape
    basis = list(basis_indices)

    for it in range(1, max_iter+1):
        B = A[:, basis]
        try:
            B_inv = np.linalg.inv(B)
        except np.linalg.LinAlgError:
            return {'status':'singular_base','iterations':it}

        xB = B_inv @ b
        # si existe xB negativo -> base no factible
        if np.any(xB < -tol):
            return {'status':'infeasible_base','xB':xB,'iterations':it}

        cB = c[basis]
        # calcular reduced costs: c_j - cB^T * B_inv * A_j
        pi = cB @ B_inv  # vector row length m
        reduced = c - (pi @ A)

        # prueba de optimalidad: si todos reduced <= tol (maximización) => óptimo
        if np.all(reduced <= tol):
            x = np.zeros(n)
            for i, bi in enumerate(basis):
                x[bi] = xB[i]
            z = c @ x
            return {'status':'optimal','x':x,'z':z,'iterations':it}

        # seleccionar variable entrante (mayor reduced positivo)
        entering_candidates = np.where(reduced > tol)[0]
        j = entering_candidates[np.argmax(reduced[entering_candidates])]

        # dirección d = B_inv * A_j
        A_j = A[:, j]
        d = B_inv @ A_j

        if np.all(d <= tol):
            return {'status':'unbounded','iterations':it}

        # cociente mínimo
        ratios = []
        for i in range(m):
            if d[i] > tol:
                ratios.append((xB[i] / d[i], i))
        ratio, leave_idx = min(ratios, key=lambda x: (x[0], x[1]))

        # actualizar base
        basis[leave_idx] = j

    return {'status':'max_iter','iterations':max_iter}

# -----------------------
# Ejemplo de uso
# -----------------------

if __name__ == "__main__":
    # Ejemplo clásico:
    # Max z = 3x1 + 2x2
    # s.a.
    #  x1 +  x2 <= 4
    # 2x1 +  x2 <= 5
    #  x1 + 2x2 <= 6
    # x1,x2 >= 0

    A = [[1,1],
         [2,1],
         [1,2]]
    b = [4,5,6]
    c = [3,2]
    senses = ['<=','<=','<=']  # todas <=

    A_std, b_std, c_std, var_names, basis, artificial_idxs, orig_n, flipped = to_standard_form(A,b,c,senses,objective='max')
    print("Matriz aumentada A_std:\n", A_std)
    print("b_std:", b_std)
    print("c_std:", c_std)
    print("var names:", var_names)
    print("base inicial (indices):", basis)
    print("artificials:", artificial_idxs)

    res = simplex_tableau_bigM(A_std, b_std, c_std, var_names, basis, artificial_idxs, M=1e8)
    print("Resultado Simplex Tabular Big-M:", res)

    # Revisado (usando la misma forma estándar y base inicial)
    res_rev = revised_simplex(A_std, b_std, c_std, basis)
    print("Resultado Simplex Revisado:", res_rev)
