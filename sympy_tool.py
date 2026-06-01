from sympy import *

t=symbols('t')

def prompt(msg):
    return input(f'\n{msg}\n> ').strip()

def get_symbols():
    raw=prompt('enter all symbols used in the system (space-separated):')
    names=raw.split()
    sd={}
    for n in names:
        pos=input(f'  is {n} positive? (y/n): ').strip().lower()=='y'
        sd[n]=symbols(n,positive=True) if pos else symbols(n)
    return sd

def parse_expr(s,sd):
    return sympify(s,locals=sd)

def enter_system():
    sd=get_symbols()
    n=int(prompt('how many state variables?'))
    states=[]
    eqs=[]
    names=[]
    for i in range(n):
        var=prompt(f'state variable {i+1} name (single letter/symbol):')
        names.append(var)
        states.append(parse_expr(var,sd))
        rhs=prompt(f'd{var}/dt =')
        eqs.append(parse_expr(rhs,sd))
    print('\nsystem entered:')
    for i in range(n):
        print(f'  d{names[i]}/dt = {eqs[i]}')
    return sd,states,eqs,names

def task_equilibria(sd,states,eqs,names,results):
    print('\n-- equilibrium analysis --')
    print('solving...')
    equil=solve(eqs,states)
    out=f'equilibria: {equil}'
    print(f'\n{out}')
    results.append(('equilibrium analysis',out))

def task_jacobian(sd,states,eqs,names,results):
    print('\n-- jacobian + stability --')
    F=Matrix(eqs)
    state_vec=Matrix(states)
    J=F.jacobian(state_vec)
    out=f'jacobian:\n{J}'
    print(f'\n{out}')
    results.append(('jacobian',out))
    while True:
        sub=input('\nevaluate at an equilibrium point? (y/n): ').strip().lower()
        if sub!='y':
            break
        label=prompt('label for this equilibrium (e.g. DFE, EE, origin):')
        subs_list=[]
        for v in states:
            val=prompt(f'  {v} =')
            subs_list.append((v,parse_expr(val,sd)))
        J_eval=J.subs(subs_list)
        evals=J_eval.eigenvals()
        evals_simplified={simplify(k):v for k,v in evals.items()}
        out2=(f'jacobian at {label}: {J_eval}\n'
              f'eigenvalues: {evals_simplified}')
        print(f'\n{out2}')
        results.append((f'stability at {label}',out2))

def task_r0(sd,states,eqs,names,results):
    print('\n-- r0 via next-generation matrix --')
    n=int(prompt('number of infected compartments:'))
    print('\nenter F matrix (new infection terms only):')
    F_entries=[]
    for i in range(n):
        row=[]
        for j in range(n):
            entry=prompt(f'  F[{i+1},{j+1}] =')
            row.append(parse_expr(entry,sd))
        F_entries.append(row)
    print('\nenter V matrix (outflow terms, positive):')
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
    evals=list(K.eigenvals().keys())
    evals_s=[simplify(e) for e in evals]
    out=f'NGM K=F*V^-1:\n{K}\neigenvalues (R0 candidates): {evals_s}'
    print(f'\n{out}')
    results.append(('R0',out))

def task_integrate(sd,states,eqs,names,results):
    print('\n-- symbolic integration --')
    expr=prompt('expression to integrate:')
    var=prompt('with respect to:')
    e=parse_expr(expr,sd)
    v=parse_expr(var,sd)
    defn=input('definite integral? (y/n): ').strip().lower()
    if defn=='y':
        a=parse_expr(prompt('lower bound:'),sd)
        b=parse_expr(prompt('upper bound:'),sd)
        result=simplify(integrate(e,(v,a,b)))
    else:
        result=integrate(e,v)
    out=f'integral of {e} w.r.t. {v} = {result}'
    print(f'\n{out}')
    results.append(('integration',out))

def task_factor(sd,states,eqs,names,results):
    print('\n-- factor / simplify --')
    expr=prompt('expression:')
    e=parse_expr(expr,sd)
    out=(f'original:   {e}\n'
         f'factored:   {factor(e)}\n'
         f'expanded:   {expand(e)}\n'
         f'simplified: {simplify(e)}')
    print(f'\n{out}')
    results.append(('simplification',out))

def task_solve_ode(sd,states,eqs,names,results):
    print('\n-- solve ode (single equation) --')
    print('available state variables:', names)
    fname=prompt('which variable to solve for?')
    idx=names.index(fname)
    f=Function(fname)
    local={**sd,fname:f}
    rhs_expr=eqs[idx]
    ode_eq=Eq(f(t).diff(t),rhs_expr.subs(parse_expr(fname,sd),f(t)))
    sol=dsolve(ode_eq,f(t))
    out=f'general solution: {sol}'
    print(f'\n{out}')
    ic=input('apply initial condition? (y/n): ').strip().lower()
    if ic=='y':
        t0v=parse_expr(prompt('t0 ='),sd)
        y0v=parse_expr(prompt(f'{fname}(t0) ='),sd)
        C1=symbols('C1')
        c1v=solve(sol.rhs.subs(t,t0v)-y0v,C1)
        if c1v:
            particular=sol.subs(C1,c1v[0])
            out+=f'\nparticular solution: {particular}'
            print(f'particular solution: {particular}')
    results.append(('ode solution',out))

TASKS={
    '1':('solve ode (single equation)',task_solve_ode),
    '2':('equilibrium analysis',task_equilibria),
    '3':('jacobian + stability',task_jacobian),
    '4':('r0 (next-generation matrix)',task_r0),
    '5':('symbolic integration',task_integrate),
    '6':('factor / simplify',task_factor),
}

def print_results(results):
    print('\n'+'='*40)
    print('results summary')
    print('='*40)
    for label,content in results:
        print(f'\n[{label}]')
        print(content)
    print('='*40)

def main():
    print('='*40)
    print('sympy modeling tool v2')
    print('='*40)
    while True:
        sd,states,eqs,names=enter_system()
        results=[]
        while True:
            print('\ntasks:')
            for k,(v,_) in TASKS.items():
                print(f'  {k}. {v}')
            print('  p. print results so far')
            print('  n. new system')
            print('  q. quit')
            choice=input('\nselect task: ').strip().lower()
            if choice=='q':
                print_results(results)
                return
            elif choice=='n':
                print_results(results)
                break
            elif choice=='p':
                print_results(results)
            elif choice in TASKS:
                try:
                    TASKS[choice][1](sd,states,eqs,names,results)
                except Exception as e:
                    print(f'\nerror: {e}')
            else:
                print('invalid choice')

if __name__=='__main__':
    main()
