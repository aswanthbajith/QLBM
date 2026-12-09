/*  Lattice Boltzmann sample, written in C++, using the OpenLB
 *  library
 *
 *  Copyright (C) 2024 Michael Rennick, Tim Bingert
 *  E-mail contact: info@openlb.net
 *  The most recent release of OpenLB can be downloaded at
 *  <http://www.openlb.net/>
 *
 * Modified on 2026-12-09 for the matched closed-tank Aer comparison.
 * This derivative is based on OpenLB's contactAngle2d example; OpenLB source
 * files are not included in this repository.
 *
 *  This program is free software; you can redistribute it and/or
 *  modify it under the terms of the GNU General Public License
 *  as published by the Free Software Foundation; either version 2
 *  of the License, or (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public
 *  License along with this program; if not, write to the Free
 *  Software Foundation, Inc., 51 Franklin Street, Fifth Floor,
 * Boston, MA  02110-1301, USA.
 */

// Closed-tank adaptation of OpenLB contactAngle2d. Single CPU block only.
// OpenLB performs both collisions, all interior streaming, and phase coupling.
// Boundary links are explicitly specular; the solid faces are halfway outside the fluid nodes.
#include <olb.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>

using namespace olb;
using namespace olb::descriptors;
using namespace olb::names;
using T = double;
using NS = D2Q9<RHO,NABLARHO,FORCE,EXTERNAL_FORCE,BODY_FORCE,TAU_EFF>;
using CH = D2Q9<FORCE,SOURCE,SOURCE_OLD,PHIWETTING,VELOCITY,OLD_PHIU,STATISTIC,CHEM_POTENTIAL,BOUNDARY>;
using Tank = Case<NavierStokes,Lattice<T,NS>,Component1,Lattice<T,CH>>;
using Mix = LinearTauViscosity;
using NSDyn = MultiPhaseIncompressibleBGKdynamics<T,NS>;
using Couple = WellBalancedCahnHilliardPostProcessor<Mix>;
constexpr int nx=48, ny=24;
constexpr T tau=.77, phaseTau=.8, sigma=1./750., width=4., g=.00055;
constexpr T alpha=2.5e-6;
constexpr T phase(int x, int y) {
  return .5*(1.+.68*std::tanh(std::min(11.5-x,14.5-y)/2.));
}
constexpr T density(T c) { return .25+.75*c; }

template<bool Match> struct PhaseEquilibrium {
  using parameters = meta::list<>;
  static std::string getName() { return "TankCahnHilliardEquilibrium"; }
  template<typename D, typename M> struct type {
    using Momenta = typename M::template type<D>;
    template<typename C, typename R, typename U, typename E, typename V=typename C::value_t>
    CellStatistic<V> compute(C& cell, R& rho, U& u, E& eq) any_platform {
      const auto mu = V(Match ? alpha : 1.) * cell.template getField<CHEM_POTENTIAL>();
      eq[0] = rho-(1-descriptors::t<V,D>(0))*mu-descriptors::t<V,D>(0);
      for (int i=1;i<D::q;++i) eq[i]=descriptors::t<V,D>(i)*(mu-1);
      return {rho,util::normSqr<V,D::d>(u)};
    }
    template<typename C, typename P, typename E, typename V=typename C::value_t>
    CellStatistic<V> compute(C& cell,P&,E& eq) any_platform {
      V rho,u[D::d];
      Momenta().computeRhoU(cell,rho,u);
      return compute(cell,rho,u,eq);
    }
  };
};
template<bool Match> using CHDyn= dynamics::Tuple<T,CH,momenta::ExternalVelocityTuple,
  PhaseEquilibrium<Match>, collision::BGK, forcing::WellBalancedCahnHilliard>;

template<class F> void bulk(F f) {
  for(int y=0;y<ny;++y) for(int x=0;x<nx;++x) f(x,y);
}
template<class F> void halo(F f) {
  for(int y=-1;y<=ny;++y) for(int x=-1;x<=nx;++x)
    if(x<0||y<0||x>=nx||y>=ny) f(x,y,std::clamp(x,0,nx-1),std::clamp(y,0,ny-1));
}

struct Link {int x,y,d,X,Y,D;};
template<class Desc> std::vector<Link> buildWallLinks() {
  std::vector<Link> links;
  bulk([&](int x,int y){
    for(int d=1;d<9;++d) {
      auto v=descriptors::c<Desc>(d);
      int X=x+v[0],Y=y+v[1];
      bool hitX=X<0||X>=nx,hitY=Y<0||Y>=ny;
      if(!hitX&&!hitY) continue;
      int dx=hitX?-v[0]:v[0],dy=hitY?-v[1]:v[1];
      int rev=1;
      while(rev<9 && (descriptors::c<Desc>(rev,0)!=dx||descriptors::c<Desc>(rev,1)!=dy)) ++rev;
      if(rev==9 || descriptors::t<T,Desc>(rev)!=descriptors::t<T,Desc>(d))
        throw std::runtime_error("invalid wall reflection or shifted weight");
      links.push_back({x,y,d,hitX?x:X,hitY?y:Y,rev});
    }
  });
  return links;
}

template<class Desc> void streamClosed(SuperLattice<T,Desc>& lattice) {
  static const auto links=buildWallLinks<Desc>();
  auto& block=lattice.getBlock(0);
  std::vector<T> outgoing;
  outgoing.reserve(links.size());
  for(const auto& l:links) outgoing.push_back(block.get(l.x,l.y)[l.d]);
  lattice.stream(); // OpenLB propagation, including all interior links
  for(std::size_t n=0;n<links.size();++n) {
    const auto& l=links[n];
    block.get(l.X,l.Y)[l.D]=outgoing[n];
  }
}

template<class Desc> void checkStreaming(SuperLattice<T,Desc>& lattice) {
  auto& b=lattice.getBlock(0);
  auto direction=[](int dx,int dy){
    for(int d=0;d<9;++d)
      if(descriptors::c<Desc>(d,0)==dx&&descriptors::c<Desc>(d,1)==dy) return d;
    throw std::runtime_error("missing direction");
  };
  auto ne=direction(1,1),nw=direction(-1,1),sw=direction(-1,-1);
  b.get(47,7)[ne]=.123;
  b.get(47,23)[ne]=.234;
  b.get(6,7)[ne]=.345;
  streamClosed(lattice);
  if(b.get(47,8)[nw]!=.123||b.get(47,23)[sw]!=.234||b.get(7,8)[ne]!=.345)
    throw std::runtime_error("wall and interior streaming tracer failed");
}

void refreshPhase(Tank& tank) {
  auto& scl=tank.getLattice(Component1{});
  auto& b=scl.getBlock(0);
  scl.executePostProcessors(stage::PostStream()); // refresh moments after reflecting populations
  halo([&](int x,int y,int X,int Y){
    auto src=b.get(X,Y); auto dst=b.get(x,y);
    dst.setField<STATISTIC>(src.getField<STATISTIC>());
    dst.setField<PHIWETTING>(src.getField<PHIWETTING>());
    dst.setField<BOUNDARY>(0.);
  });
  scl.executePostProcessors(stage::ChemPotCalc());
  halo([&](int x,int y,int X,int Y){
    b.get(x,y).setField<CHEM_POTENTIAL>(b.get(X,Y).getField<CHEM_POTENTIAL>());
  });
}

T initialPressure(int x,int y,T mu,bool forceMatched) {
  T p=-.5*density(phase(x,y));
  for(int j=y;j<ny;++j) p+=density(phase(x,j));
  p*=g;
  if(!forceMatched) return p;
  T grad[2]{};
  for(int d=1;d<9;++d){
    auto v=descriptors::c<CH>(d);
    T phi=2*phase(std::clamp(x+v[0],0,nx-1),std::clamp(y+v[1],0,ny-1))-1.;
    for(int i=0;i<2;++i) grad[i]+=3*descriptors::t<T,CH>(d)*v[i]*phi;
  }
  T c=phase(x,y),phi=2*c-1;
  return p+.002*(grad[0]*grad[0]+grad[1]*grad[1])+.00025*std::pow(phi*phi-1.,2)-c*mu;
}

int main(int argc,char** argv){
  initialize(&argc,&argv);
  int steps=argc>1?std::stoi(argv[1]):800;
  std::string output=argc>2?argv[2]:"openlb_fields.csv";
  std::string variant=argc>3?argv[3]:"matched";
  if(steps<0 || (variant!="matched"&&variant!="hydrostatic"&&variant!="stock-mobility"))
    throw std::runtime_error("usage: aerDamBreak2d [steps] [fields.csv] [matched|hydrostatic|stock-mobility]");
  if(singleton::mpi().getSize()!=1) throw std::runtime_error("single CPU block required");
  Tank::ParametersD p;
  IndicatorCuboid2D<T> domain(Vector<T,2>{nx-1.,ny-1.},Vector<T,2>{0.,0.});
  Mesh<T,2> mesh(domain,1.,1);
  mesh.setOverlap(2);
  mesh.getCuboidDecomposition().setPeriodicity({false,false});
  Tank tank(p,mesh);
  auto& geometry=tank.getGeometry();
  geometry.rename(0,1);
  auto& ns=tank.getLattice(NavierStokes{});
  auto& ch=tank.getLattice(Component1{});
  ns.setUnitConverter<UnitConverterFromResolutionAndRelaxationTime<T,NS>>(48,tau,48.,1.,.09,1.);
  ch.setUnitConverter(ns.getUnitConverter());
  auto& nb=ns.getBlock(0);
  auto& cb=ch.getBlock(0);
  if(nb.getNx()!=nx||nb.getNy()!=ny)
    throw std::runtime_error("dimensions "+std::to_string(nb.getNx())+" x "+std::to_string(nb.getNy()));
  bool matchedMobility=variant!="stock-mobility";
  bool pressureMatch=variant!="hydrostatic";
  dynamics::set<NSDyn>(ns,geometry.getMaterialIndicator(1));
  if(matchedMobility) dynamics::set<CHDyn<true>>(ch,geometry.getMaterialIndicator(1));
  else dynamics::set<CHDyn<false>>(ch,geometry.getMaterialIndicator(1));
  ch.addPostProcessor<stage::PostStream>(geometry.getMaterialIndicator(1),meta::id<RhoWettingStatistics>());
  ch.addPostProcessor<stage::ChemPotCalc>(geometry.getMaterialIndicator(1),meta::id<ChemPotentialPhaseFieldProcessor>());
  ns.setParameter<OMEGA>(1./tau);
  ch.setParameter<OMEGA>(matchedMobility?1./phaseTau:1.);
  ch.setParameter<SCALAR>(sigma);
  ch.setParameter<INTERFACE_WIDTH>(width);
  ch.setParameter<ADDEND>(0.);
  auto& coupling=tank.setCouplingOperator("Coupling",Couple{},NavierStokes{},ns,Component1{},ch);
  coupling.restrictTo(geometry.getMaterialIndicator(1));
  coupling.setParameter<Mix::TAUS>({tau,tau});
  coupling.setParameter<Mix::RHOS>({.25,1.});
  ns.initialize(); ch.initialize();
  checkStreaming(ns); checkStreaming(ch);
  T u0[2]{};
  bulk([&](int x,int y){
    auto n=nb.get(x,y); auto c=cb.get(x,y);
    n.setField<RHO>(density(phase(x,y)));
    n.setField<TAU_EFF>(tau);
    n.setField<EXTERNAL_FORCE>(Vector<T,2>{0.,-g});
    n.setField<FORCE>(Vector<T,2>{0.,-g});
    n.iniEquilibrium(initialPressure(x,y,0,false),u0);
    c.iniEquilibrium(phase(x,y),u0);
  });
  refreshPhase(tank);
  coupling.apply();
  bulk([&](int x,int y){
    auto n=nb.get(x,y); auto c=cb.get(x,y);
    auto a=n.getField<FORCE>();
    const T corrected=initialPressure(x,y,c.getField<CHEM_POTENTIAL>(),pressureMatch)
      - n.getField<RHO>()*.1*(a[0]*a[0]+a[1]*a[1]); // w0/[8(1-w0)] = 0.1
    n.iniEquilibrium(corrected,u0);
    c.iniEquilibrium(phase(x,y),u0);
    c.setField<SOURCE_OLD>(0.);
  });
  refreshPhase(tank);
  coupling.apply();
  std::ofstream out(output);
  if(!out) throw std::runtime_error("cannot open output");
  out<<std::setprecision(17)<<"step,x,y,liquid_fraction,density,pressure,ux,uy,ax,ay\n";
  auto save=[&](int t){
    T vol=0,minPhase=1,maxPhase=0,maxSpeed=0;
    int front=0;
    bulk([&](int x,int y){
      auto n=nb.get(x,y); auto c=cb.get(x,y);
      T f=c.computeRho(),rho=n.getField<RHO>(),pres=n.computeRho(),u[2]{};
      n.computeU(u); auto F=n.getField<FORCE>();
      if(!std::isfinite(f)||!std::isfinite(rho)||!std::isfinite(pres)||!std::isfinite(u[0])||!std::isfinite(u[1]))
        throw std::runtime_error("nonfinite step "+std::to_string(t)+" at "+std::to_string(x)+","+std::to_string(y)+" c="+std::to_string(f)+" rho="+std::to_string(rho)+" p="+std::to_string(pres)+" u="+std::to_string(u[0])+","+std::to_string(u[1])+" ax="+std::to_string(F[0])+" ay="+std::to_string(F[1]));
      vol+=f; minPhase=std::min(minPhase,f); maxPhase=std::max(maxPhase,f);
      maxSpeed=std::max(maxSpeed,std::hypot(u[0],u[1]));
      if(y<3 && f>.5) front=std::max(front,x+1);
      if(t<=2||t%10==0||t==steps)
        out<<t<<','<<x<<','<<y<<','<<f<<','<<rho<<','<<pres<<','<<u[0]<<','<<u[1]<<','<<F[0]<<','<<F[1]<<'\n';
    });
    if(t==0||t<=2||t%100==0||t==steps)
      std::cout<<std::setprecision(12)<<"step="<<t<<" phase_sum="<<vol<<" front="<<front
      <<" range=["<<minPhase<<','<<maxPhase<<"] max_speed="<<maxSpeed<<std::endl;
    if(t==0 && (std::abs(vol-309.0119151094866)>1e-10 || front!=12 || maxSpeed>1e-10))
      throw std::runtime_error("step-zero phase or force-aware velocity does not match");
    if(minPhase<-.25 || maxPhase>1.25 || maxSpeed>.25)
      throw std::runtime_error("unstable OpenLB state at timestep "+std::to_string(t));
  };
  save(0);
  for(int t=1;t<=steps;++t){
    ns.collide(); ch.collide();
    streamClosed(ns); streamClosed(ch);
    refreshPhase(tank);
    coupling.apply();
    save(t);
  }
  std::cout<<"completed "<<steps<<" OpenLB steps ("<<variant<<")"<<std::endl;
}
