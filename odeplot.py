#!/usr/bin/env python3
# odeplot.py -- interactive dfield/pplane plotter
#
# ── version history ───────────────────────────────────────────────────────────
# v1  cli-only: prompts in terminal, no gui, separate dfield()/pplane()/main()
#     trajectories via cli, no click-to-add, no widget controls
#     dead code preserved below under v1 dead code
#
# v2  gui rewrite: matplotlib widget panel (TextBox,Slider,RadioButtons)
#     click-to-add-trajectory via mpl_connect button_press_event
#     arrow color selector and density slider wired to live state
#     bug: fig.text() labels at same (x,y) as textbox axes → text bled into fields
#
# v3  fixed label bleed: replaced fig.text() adjacent to boxes with TextBox
#     built-in label param; label renders inside its own axes, can't bleed
#     fig.text() kept only for section headers clearly above their widgets
#     bug: set_xlim/set_ylim inside try after quiver → silent blank on exception
#
# v4  fixed silent blank plot: moved set_xlim/set_ylim above try block
#     added _status.set_text() in except to surface errors
#
# v5  fixed dfield NoneType crash: _eval passed y=None for dfield calls
#     expressions using 'y' → "unsupported operand: float * NoneType"
#     fix: pass y=Yg alongside x so both 'x' and 'y' resolve to state var
#     added nullcline toggle; pplane draws dx/dt=0 and dy/dt=0;
#     dfield draws dy/dt=0 only; 300-point contour grid
# ─────────────────────────────────────────────────────────────────────────────
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.widgets import Button,TextBox,Slider,RadioButtons
from matplotlib.lines import Line2D
from scipy.integrate import solve_ivp
import warnings
warnings.filterwarnings('ignore')
# ── math helpers ──────────────────────────────────────────────────────────────
_ENV={
    'sin':np.sin,'cos':np.cos,'tan':np.tan,'exp':np.exp,
    'log':np.log,'sqrt':np.sqrt,'abs':np.abs,'pi':np.pi,'e':np.e,
}
def _eval(expr,x,y=None,t=0.0):
    env=dict(_ENV)
    env.update({'x':x,'y':y,'t':t})
    return eval(expr,{"__builtins__":{}},env)
# ── app (v2+) ─────────────────────────────────────────────────────────────────
class OdePlot:
    _arrow_colors=('steelblue','gray','black','darkred','darkgreen')
    _traj_cycle=plt.cm.tab10(np.linspace(0,1,10))
    def __init__(self):
        self.mode='PPLANE'
        self.fx='-0.002*x*y + 0.3*y'
        self.gy='0.002*x*y - 0.3*y'
        self.xmin=0.0; self.xmax=100.0
        self.ymin=0.0; self.ymax=100.0
        self.tlo=0.0; self.thi=200.0
        self.density=20
        self.acol='steelblue'
        self._trajs=[]
        self._nc=[]
        self._tidx=0
        self._ready=False
        self._show_nc=False
        self._build()
    # v3: built-in TextBox label; no external fig.text adjacent to boxes
    def _tb(self,rect,label,initial,cb):
        ax=self.fig.add_axes(rect)
        tb=TextBox(ax,label,initial=initial,textalignment='left')
        tb.on_submit(cb)
        return ax,tb
    def _build(self):
        self.fig=plt.figure(figsize=(14,9))
        self.fig.patch.set_facecolor('#f0f0f0')
        self.ax=self.fig.add_axes([0.04,0.05,0.60,0.91])
        self.ax.set_facecolor('white')
        L=0.675
        W=0.295
        ax_mode=self.fig.add_axes([L,0.855,W,0.10])
        self.rb_mode=RadioButtons(ax_mode,('PPLANE','DFIELD'),active=0,
                                  label_props={'fontsize':[9,9]})
        self.rb_mode.on_clicked(self._cb_mode)
        # equations -- v3: built-in TextBox labels, no external fig.text
        _,self.tb_fx=self._tb([L,0.810,W,0.036],'dx/dt=',self.fx,self._cb_fx)
        self._ax_gy,self.tb_gy=self._tb([L,0.762,W,0.036],'dy/dt=',self.gy,self._cb_gy)
        # range inputs -- headers above boxes; box top=0.714+0.030=0.744; header at 0.748
        col1=L+0.155
        self.fig.text(L+0.04,0.748,'min',fontsize=7,color='#555')
        self.fig.text(col1+0.04,0.748,'max',fontsize=7,color='#555')
        _,self.tb_xn=self._tb([L,0.714,0.135,0.030],'x ','0.0',lambda v:self._fset('xmin',v))
        _,self.tb_xx=self._tb([col1,0.714,0.135,0.030],'','100.0',lambda v:self._fset('xmax',v))
        _,self.tb_yn=self._tb([L,0.675,0.135,0.030],'y ','0.0',lambda v:self._fset('ymin',v))
        _,self.tb_yx=self._tb([col1,0.675,0.135,0.030],'','100.0',lambda v:self._fset('ymax',v))
        _,self.tb_tn=self._tb([L,0.636,0.135,0.030],'t ','0.0',lambda v:self._fset('tlo',v))
        _,self.tb_tx=self._tb([col1,0.636,0.135,0.030],'','200.0',lambda v:self._fset('thi',v))
        self.fig.text(L,0.608,'arrow density',fontsize=8,color='#444')
        ax_dens=self.fig.add_axes([L,0.590,W,0.022])
        self.sl_dens=Slider(ax_dens,'',10,40,valinit=20,valstep=1)
        self.sl_dens.on_changed(lambda v:setattr(self,'density',int(v)))
        self.fig.text(L,0.558,'arrow color',fontsize=8,color='#444')
        ax_ac=self.fig.add_axes([L,0.408,W,0.145])
        self.rb_ac=RadioButtons(ax_ac,self._arrow_colors,active=0,
                                label_props={'fontsize':[8]*5})
        self.rb_ac.on_clicked(lambda v:setattr(self,'acol',v))
        hw=(W-0.015)/2
        ax_bp=self.fig.add_axes([L,0.345,hw,0.048])
        ax_bc=self.fig.add_axes([L+hw+0.015,0.345,hw,0.048])
        self.btn_plot=Button(ax_bp,'Plot Field',color='#d0e8ff',hovercolor='#a8d0ff')
        self.btn_clear=Button(ax_bc,'Clear Paths',color='#ffe0d0',hovercolor='#ffb8a0')
        self.btn_plot.on_clicked(self._cb_plot)
        self.btn_clear.on_clicked(self._cb_clear)
        # v5: nullcline toggle
        ax_nc=self.fig.add_axes([L,0.285,W,0.048])
        self.btn_nc=Button(ax_nc,'Nullclines: OFF',color='#e8e8e8',hovercolor='#d0d0d0')
        self.btn_nc.on_clicked(self._cb_nc)
        self._status=self.fig.text(0.04,0.005,'',fontsize=8,color='#555')
        self.fig.canvas.mpl_connect('button_press_event',self._cb_click)
        plt.show()
    # ── callbacks ─────────────────────────────────────────────────────────────
    def _cb_mode(self,label):
        self.mode=label
        self._ax_gy.set_visible(label=='PPLANE')
        self.fig.canvas.draw_idle()
    def _cb_fx(self,v): self.fx=v.strip()
    def _cb_gy(self,v): self.gy=v.strip()
    def _fset(self,attr,val):
        try: setattr(self,attr,float(val))
        except ValueError: pass
    def _cb_plot(self,_=None):
        self.ax.cla()
        self._trajs.clear(); self._nc.clear(); self._tidx=0
        self._draw_field()
        if self._show_nc:
            self._draw_nc()
        self._ready=True
        self.fig.canvas.draw_idle()
    def _cb_clear(self,_=None):
        for obj in self._trajs:
            try: obj.remove()
            except Exception: pass
        self._trajs.clear(); self._tidx=0
        self.fig.canvas.draw_idle()
    def _cb_nc(self,_=None):
        self._show_nc=not self._show_nc
        self.btn_nc.label.set_text('Nullclines: ON' if self._show_nc else 'Nullclines: OFF')
        self.btn_nc.ax.set_facecolor('#c8f0c8' if self._show_nc else '#e8e8e8')
        if not self._ready:
            self.fig.canvas.draw_idle(); return
        if self._show_nc:
            self._draw_nc()
        else:
            self._clear_nc()
        self.fig.canvas.draw_idle()
    def _cb_click(self,event):
        if event.inaxes is not self.ax: return
        if event.button!=1: return
        if not self._ready: return
        self._add_traj(event.xdata,event.ydata)
        self.fig.canvas.draw_idle()
    # ── drawing ───────────────────────────────────────────────────────────────
    def _draw_field(self):
        # v4: limits set before try so axes is always correctly ranged
        self.ax.set_xlim(self.xmin,self.xmax)
        self.ax.set_ylim(self.ymin,self.ymax)
        self.ax.grid(True,alpha=0.25)
        xv=np.linspace(self.xmin,self.xmax,self.density)
        yv=np.linspace(self.ymin,self.ymax,self.density)
        Xg,Yg=np.meshgrid(xv,yv)
        try:
            if self.mode=='PPLANE':
                U=_eval(self.fx,Xg,Yg)
                V=_eval(self.gy,Xg,Yg)
                self.ax.set_title(f'PPLANE\ndx/dt={self.fx}\ndy/dt={self.gy}',fontsize=9)
                self.ax.set_xlabel('x',fontsize=10)
                self.ax.set_ylabel('y',fontsize=10)
            else:
                U=np.ones((self.density,self.density))
                # v5: pass y=Yg so 'y' in expr resolves to state var (not None)
                V=_eval(self.fx,Yg,y=Yg,t=Xg)
                self.ax.set_title(f'DFIELD\ndy/dt={self.fx}',fontsize=9)
                self.ax.set_xlabel('t',fontsize=10)
                self.ax.set_ylabel('y',fontsize=10)
            norm=np.sqrt(U**2+V**2); norm[norm==0]=1
            self.ax.quiver(Xg,Yg,U/norm,V/norm,color=self.acol,alpha=0.55,
                           scale=self.density*1.5,width=0.003,angles='xy')
            self._status.set_text('click plot to add trajectory')
        except Exception as ex:
            # v4: surface error instead of silent blank
            self.ax.set_title(f'error: {ex}',color='red',fontsize=9)
            self._status.set_text(f'field error: {ex}')
    def _draw_nc(self):
        n=300
        xv=np.linspace(self.xmin,self.xmax,n)
        yv=np.linspace(self.ymin,self.ymax,n)
        Xg,Yg=np.meshgrid(xv,yv)
        try:
            if self.mode=='PPLANE':
                U=_eval(self.fx,Xg,Yg)
                V=_eval(self.gy,Xg,Yg)
                cs1=self.ax.contour(Xg,Yg,U,levels=[0],
                                    colors=['#e63946'],linestyles=['--'],linewidths=[1.6])
                cs2=self.ax.contour(Xg,Yg,V,levels=[0],
                                    colors=['#2a9d8f'],linestyles=['--'],linewidths=[1.6])
                p1=Line2D([],[],color='#e63946',ls='--',lw=1.6,label='dx/dt=0')
                p2=Line2D([],[],color='#2a9d8f',ls='--',lw=1.6,label='dy/dt=0')
                leg=self.ax.legend(handles=[p1,p2],fontsize=8,loc='upper right')
                self._nc+=[cs1,cs2,leg]
            else:
                # v5: same fix for nullcline eval in dfield mode
                V=_eval(self.fx,Yg,y=Yg,t=Xg)
                cs=self.ax.contour(Xg,Yg,V,levels=[0],
                                   colors=['#e63946'],linestyles=['--'],linewidths=[1.6])
                p=Line2D([],[],color='#e63946',ls='--',lw=1.6,label='dy/dt=0')
                leg=self.ax.legend(handles=[p],fontsize=8,loc='upper right')
                self._nc+=[cs,leg]
        except Exception as ex:
            self._status.set_text(f'nullcline error: {ex}')
    def _clear_nc(self):
        for obj in self._nc:
            try:
                if hasattr(obj,'collections'):
                    for c in obj.collections: c.remove()
                else:
                    obj.remove()
            except Exception: pass
        self._nc.clear()
    def _add_traj(self,x0,y0):
        col=self._traj_cycle[self._tidx%10]
        self._tidx+=1
        tspan=(self.tlo,self.thi)
        t_eval=np.linspace(self.tlo,self.thi,6000)
        try:
            if self.mode=='PPLANE':
                fx,gy=self.fx,self.gy
                def rhs(t,z): return [_eval(fx,z[0],z[1]),_eval(gy,z[0],z[1])]
                sol=solve_ivp(rhs,tspan,[x0,y0],t_eval=t_eval,method='RK45',max_step=0.2)
                l,=self.ax.plot(sol.y[0],sol.y[1],color=col,lw=1.8)
            else:
                fx=self.fx
                # v5: pass y=z[0] so 'y' in dfield expr resolves correctly
                def rhs(t,z): return [_eval(fx,z[0],y=z[0],t=t)]
                sol=solve_ivp(rhs,tspan,[y0],t_eval=t_eval,method='RK45',max_step=0.2)
                l,=self.ax.plot(sol.t,sol.y[0],color=col,lw=1.8)
            d,=self.ax.plot(x0,y0,'o',color=col,ms=5)
            self._trajs+=[l,d]
            self._status.set_text(f'trajectory from ({x0:.1f},{y0:.1f})')
        except Exception as ex:
            self._status.set_text(f'trajectory error: {ex}')
# =============================================================================
# v1 dead code -- cli interface, replaced entirely by OdePlot class in v2
# =============================================================================
# def safe_eval(expr,x,y=None,t=0.0):
#     # v1 version of _eval; renamed with _ prefix in v2
#     env={'x':x,'y':y,'t':t,'sin':np.sin,'cos':np.cos,'tan':np.tan,
#          'exp':np.exp,'log':np.log,'sqrt':np.sqrt,'abs':np.abs,'pi':np.pi,'e':np.e}
#     return eval(expr,{"__builtins__":{}},env)
# def parse_floats(prompt,n):
#     # v1: cli float input helper
#     while True:
#         raw=input(prompt).strip().split()
#         try:
#             vals=[float(v) for v in raw]
#             if len(vals)==n: return vals
#             print(f'  enter exactly {n} value(s)')
#         except ValueError: print('  invalid input')
# def parse_int(prompt,lo,hi):
#     # v1: cli bounded int input helper
#     while True:
#         try:
#             v=int(input(prompt).strip())
#             if lo<=v<=hi: return v
#             print(f'  enter integer between {lo} and {hi}')
#         except ValueError: print('  invalid input')
# def get_ics(prompt):
#     # v1: cli initial conditions input; replaced by click-to-add in v2
#     ics=[]; print(prompt); print("  enter one ic per line; blank to finish")
#     while True:
#         line=input("  > ").strip()
#         if not line:
#             if ics: break
#             print("  at least one required"); continue
#         parts=line.split()
#         try: ics.append([float(p) for p in parts])
#         except ValueError: print("  invalid; try again")
#     return ics
# def dfield():
#     # v1: cli dfield; replaced by OdePlot DFIELD mode in v2
#     print("\n── DFIELD: single ODE  dy/dt=f(t,y) ──")
#     expr=input("  dy/dt= ").strip()
#     tmin,tmax=parse_floats("  t range [tmin tmax]: ",2)
#     ymin,ymax=parse_floats("  y range [ymin ymax]: ",2)
#     density=parse_int("  arrow density (10-40): ",10,40)
#     ics=get_ics("  initial conditions t0 y0:")
#     tspan=parse_floats("  integration [t_start t_end]: ",2)
#     T=np.linspace(tmin,tmax,density); Y=np.linspace(ymin,ymax,density)
#     Tg,Yg=np.meshgrid(T,Y)
#     try: DY=safe_eval(expr,Yg,t=Tg)
#     except Exception as e: print(f"  error: {e}"); return
#     DT=np.ones_like(DY); norm=np.sqrt(DT**2+DY**2); norm[norm==0]=1
#     fig,ax=plt.subplots(figsize=(8,6))
#     ax.quiver(Tg,Yg,DT/norm,DY/norm,angles='xy',scale=density*1.5,
#               color='steelblue',alpha=0.6,width=0.003)
#     colors=plt.cm.tab10(np.linspace(0,1,len(ics)))
#     for ic,col in zip(ics,colors):
#         t0,y0=ic; t_eval=np.linspace(tspan[0],tspan[1],2000)
#         def rhs(t,y): return [safe_eval(expr,y[0],t=t)]
#         sol=solve_ivp(rhs,tspan,[y0],t_eval=t_eval,method='RK45')
#         ax.plot(sol.t,sol.y[0],color=col,lw=1.8,label=f't\u2080={t0},y\u2080={y0}')
#     ax.set_xlim(tmin,tmax); ax.set_ylim(ymin,ymax)
#     ax.set_xlabel('t'); ax.set_ylabel('y')
#     ax.set_title(f"DFIELD: dy/dt={expr}"); ax.legend(fontsize=8); ax.grid(True,alpha=0.3)
#     plt.tight_layout(); plt.show()
# def pplane():
#     # v1: cli pplane; replaced by OdePlot PPLANE mode in v2
#     print("\n── PPLANE: dx/dt=f(x,y), dy/dt=g(x,y) ──")
#     fx=input("  dx/dt= ").strip(); gy=input("  dy/dt= ").strip()
#     xmin,xmax=parse_floats("  x range [xmin xmax]: ",2)
#     ymin,ymax=parse_floats("  y range [ymin ymax]: ",2)
#     density=parse_int("  arrow density (10-40): ",10,40)
#     ics=get_ics("  initial conditions x0 y0:")
#     tspan=parse_floats("  integration [t_start t_end]: ",2)
#     X=np.linspace(xmin,xmax,density); Y=np.linspace(ymin,ymax,density)
#     Xg,Yg=np.meshgrid(X,Y)
#     try: U=safe_eval(fx,Xg,Yg); V=safe_eval(gy,Xg,Yg)
#     except Exception as e: print(f"  error: {e}"); return
#     norm=np.sqrt(U**2+V**2); norm[norm==0]=1
#     fig,ax=plt.subplots(figsize=(8,8))
#     ax.quiver(Xg,Yg,U/norm,V/norm,angles='xy',scale=density*1.5,
#               color='steelblue',alpha=0.6,width=0.003)
#     colors=plt.cm.tab10(np.linspace(0,1,len(ics)))
#     for ic,col in zip(ics,colors):
#         x0,y0=ic
#         def rhs(t,z): return [safe_eval(fx,z[0],z[1]),safe_eval(gy,z[0],z[1])]
#         t_eval=np.linspace(tspan[0],tspan[1],5000)
#         sol=solve_ivp(rhs,tspan,[x0,y0],t_eval=t_eval,method='RK45',max_step=0.05)
#         ax.plot(sol.y[0],sol.y[1],color=col,lw=1.8,label=f'({x0},{y0})')
#         ax.plot(x0,y0,'o',color=col,ms=5)
#     ax.set_xlim(xmin,xmax); ax.set_ylim(ymin,ymax)
#     ax.set_xlabel('x'); ax.set_ylabel('y')
#     ax.set_title(f"PPLANE\ndx/dt={fx}\ndy/dt={gy}",fontsize=10)
#     ax.legend(fontsize=8); ax.grid(True,alpha=0.3); plt.tight_layout(); plt.show()
# def main():
#     # v1: cli loop; replaced by OdePlot.__init__() in v2
#     print("ODE Plotter\n  1  DFIELD\n  2  PPLANE\n  q  quit")
#     while True:
#         choice=input("\nchoice: ").strip().lower()
#         if choice=='1': dfield()
#         elif choice=='2': pplane()
#         elif choice=='q': import sys; sys.exit(0)
#         else: print("  enter 1, 2, or q")
# =============================================================================
# v2 dead code -- _build() with fig.text label bleed bug
# fig.text at x=L, textbox axes also at x=L → text rendered inside input field
# fix in v3: use TextBox built-in label param instead
# =============================================================================
# def _build_v2(self):
#     # bug: fig.text at L overlaps textbox axes starting at L
#     # self.fig.text(L,0.795,'dx/dt =',fontsize=9,va='bottom')
#     # ax_fx=self.fig.add_axes([L+0.07,0.78,0.20,0.04])
#     # self.tb_fx=TextBox(ax_fx,'',initial=self.fx)
#     # self.tb_fx.on_submit(lambda v:setattr(self,'fx',v))
#     # self.lbl_gy=self.fig.text(L,0.745,'dy/dt =',fontsize=9,va='bottom')
#     # ax_gy=self.fig.add_axes([L+0.07,0.73,0.20,0.04])
#     # self.tb_gy=TextBox(ax_gy,'',initial=self.gy)
#     # range labels same problem:
#     # self.fig.text(L,0.700,'x range:',fontsize=9,va='bottom')
#     # ax_xmin=self.fig.add_axes([L+0.08,0.685,0.08,0.035])
#     # ax_xmax=self.fig.add_axes([L+0.18,0.685,0.08,0.035])
#     pass
# =============================================================================
# v3/v4 dead code -- _draw_field with limits set after quiver
# if _eval or quiver threw, set_xlim/set_ylim never ran; axes showed [0,1]
# =============================================================================
# def _draw_field_v3(self):
#     xv=np.linspace(self.xmin,self.xmax,self.density)
#     yv=np.linspace(self.ymin,self.ymax,self.density)
#     Xg,Yg=np.meshgrid(xv,yv)
#     try:
#         if self.mode=='PPLANE':
#             U=_eval(self.fx,Xg,Yg); V=_eval(self.gy,Xg,Yg); ...
#         else:
#             U=np.ones(...)
#             V=_eval(self.fx,Yg,t=Xg)   # v3 bug: y=None; 'y' in expr → crash
#         norm=...; norm[norm==0]=1; self.ax.quiver(...)
#         self.ax.set_xlim(self.xmin,self.xmax)   # dead if quiver threw
#         self.ax.set_ylim(self.ymin,self.ymax)   # dead if quiver threw
#         self.ax.grid(...)
#     except Exception as ex:
#         self.ax.set_title(f'error: {ex}',color='red',fontsize=9)
#         # v3: no status update; v4 added self._status.set_text(...)
if __name__=='__main__':
    OdePlot()
