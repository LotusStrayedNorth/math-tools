from sympy import *

t=symbols('t')
init_printing(use_unicode=True)

TASKS={
    '1':'solve ode',
    '2':'equilibrium analysis',
    '3':'jacobian + stability',
    '4':'r0 (next-generation matrix)',
    '5':'symbolic integration',
    '6':'factoring / simplification',
}

def prompt(msg):
    return input(f'\n{msg}\n> ').strip()

def get_symbols():
    raw=prompt('enter symbols (space-separated, e.g. S I R beta gamma mu):')
    names=raw.split()
    sym_dict={}
    for n in names:
        pos=input(f'  is {n} positive? (y/n): ').strip().lower()=='y'
        sym_dict[n]=symbols(n,positive=True) if pos else symbols(n)
    return sym_dict

def parse_expr(s,sym_dict):
    return sympify(s,locals=sym_dict)

def task_solve_ode(sd):
    print('\n-- solve ode --')
    fname=prompt('name of unknown function (e.g. I):')
    f=Function(fname)
    rhs=prompt(f'enter rhs of d{fname}/dt = (use {fname}(t) for the function):')
    local={**sd,fname:f}
    rhs_expr=sympify(rhs,locals=local)
    ode=Eq(f(t).diff(t),rhs_expr)
    print(f'\node: {ode}')
    sol=dsolve(ode,f(t))
    print(f'\ngeneral solution:\n  {sol}')
    ic=input('\napply initial condition? (y/n): ').strip().lower()
    if ic=='y':
        t0=prompt('t0 =')
        y0=prompt(f'{fname}(t0) =')
        t0v=parse_expr(t0,sd)
        y0v=parse_expr(y0,sd)
        C1=symbols('C1')
        eq_ic=sol.rhs.subs(t,t0v)-y0v
        c1v=solve(eq_ic,C1)
        if c1v:
            particular=sol.subs(C1,c1v[0])
            print(f'\nparticular solution:\n  {particular}')
        else:
            print('could not solve for constant; check inputs')

def task_equilibria(sd):
    print('\n-- equilibrium analysis --')
    n=int(prompt('how many state variables?'))
    states=[]
    eqs=[]
    for i in range(n):
        var=prompt(f'state variable {i+1} name:')
        states.append(parse_expr(var,sd))
        rhs=prompt(f'd{var}/dt =')
        eqs.append(parse_expr(rhs,sd))
    print('\nsolving for equilibria (set all derivatives = 0)...')
    equil=solve(eqs,states)
    print(f'\nequilibria:\n  {equil}')

def task_jacobian(sd):
    print('\n-- jacobian + stability --')
    n=int(prompt('how many state variables?'))
    states=[]
    eqs=[]
    for i in range(n):
        var=prompt(f'state variable {i+1} name:')
        states.append(parse_expr(var,sd))
        rhs=prompt(f'd{var}/dt =')
        eqs.append(parse_expr(rhs,sd))
    F=Matrix(eqs)
    state_vec=Matrix(states)
    J=F.jacobian(state_vec)
    print(f'\njacobian:\n{J}')
    sub=input('\nevaluate at an equilibrium? (y/n): ').strip().lower()
    if sub=='y':
        subs_list=[]
        for v in states:
            val=prompt(f'  {v} =')
            subs_list.append((v,parse_expr(val,sd)))
        J_eval=J.subs(subs_list)
        print(f'\njacobian at equilibrium:\n{J_eval}')
        print(f'\neigenvalues:\n  {J_eval.eigenvals()}')
        evals=list(J_eval.eigenvals().keys())
        print('\nstability check:')
        for ev in evals:
            ev_simplified=simplify(ev)
            print(f'  eigenvalue: {ev_simplified}')

def task_r0(sd):
    print('\n-- r0 via next-generation matrix --')
    print('enter infected compartments only (e.g. E I for seir)')
    n=int(prompt('number of infected compartments:'))
    inf_vars=[]
    for i in range(n):
        var=prompt(f'infected variable {i+1}:')
        inf_vars.append(parse_expr(var,sd))
    print('\nenter F matrix (new infection terms only):')
    F_entries=[]
    for i in range(n):
        row=[]
        for j in range(n):
            entry=prompt(f'  F[{i+1},{j+1}] =')
            row.append(parse_expr(entry,sd))
        F_entries.append(row)
    print('\nenter V matrix (transition terms, outflow positive):')
    V_entries=[]
    for i in range(n):
        row=[]
        for j in range(n):
            entry=prompt(f'  V[{i+1},{j+1}] =')
            row.append(parse_expr(entry,sd))
        V_entries.append(row)
    F_mat=Matrix(F_entries)
    V_mat=Matrix(V_entries)
    K=F_mat*V_mat**-1
    print(f'\nnext-generation matrix K = F*V^-1:\n{K}')
    evals=K.eigenvals()
    print(f'\neigenvalues of K:\n  {evals}')
    print('\nR0 = spectral radius (dominant eigenvalue):')
    for ev in evals:
        print(f'  {simplify(ev)}')

def task_integrate(sd):
    print('\n-- symbolic integration --')
    expr=prompt('enter expression to integrate:')
    var=prompt('integrate with respect to (variable name):')
    e=parse_expr(expr,sd)
    v=parse_expr(var,sd)
    result=integrate(e,v)
    print(f'\n  integral: {result}')
    defn=input('definite integral? (y/n): ').strip().lower()
    if defn=='y':
        a=prompt('lower bound:')
        b=prompt('upper bound:')
        av=parse_expr(a,sd)
        bv=parse_expr(b,sd)
        result=integrate(e,(v,av,bv))
        print(f'  definite integral: {simplify(result)}')

def task_factor(sd):
    print('\n-- factoring / simplification --')
    expr=prompt('enter expression:')
    e=parse_expr(expr,sd)
    print(f'\n  factored:    {factor(e)}')
    print(f'  expanded:    {expand(e)}')
    print(f'  simplified:  {simplify(e)}')

HANDLERS={
    '1':task_solve_ode,
    '2':task_equilibria,
    '3':task_jacobian,
    '4':task_r0,
    '5':task_integrate,
    '6':task_factor,
}

def main():
    print('='*40)
    print('sympy modeling tool')
    print('='*40)
    while True:
        print('\ntasks:')
        for k,v in TASKS.items():
            print(f'  {k}. {v}')
        print('  q. quit')
        choice=input('\nselect task: ').strip().lower()
        if choice=='q':
            break
        if choice not in HANDLERS:
            print('invalid choice')
            continue
        print('\ndefine symbols for this task:')
        sd=get_symbols()
        try:
            HANDLERS[choice](sd)
        except Exception as e:
            print(f'\nerror: {e}')
        again=input('\nrun another task? (y/n): ').strip().lower()
        if again!='y':
            break

if __name__=='__main__':
    main()
