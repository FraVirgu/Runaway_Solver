#ifndef _DREAM_SOLVER_HPP
#define _DREAM_SOLVER_HPP
/* Definition of the abstract base class 'Solver', which
 * defines the interface for all equation solvers in DREAM.
 */

namespace DREAM
{
    class Solver;
    class Simulation;
    class EquationSystem;
}

#include <vector>
#include <softlib/SFile.h>
#include "DREAM/ConvergenceChecker.hpp"
#include "DREAM/DiagonalPreconditioner.hpp"
#include "DREAM/Equations/CollisionQuantityHandler.hpp"
#include "DREAM/Equations/RunawayFluid.hpp"
#include "DREAM/Solver/ExternalIterator.hpp"
#include "DREAM/UnknownQuantityEquation.hpp"
#include "DREAM/Equations/SPIHandler.hpp"
#include "DREAM/Equations/BootstrapCurrent.hpp"
#include "FVM/BlockMatrix.hpp"
#include "FVM/FVMException.hpp"
#include "FVM/MatrixInverter.hpp"
#include "FVM/TimeKeeper.hpp"
#include "FVM/UnknownQuantityHandler.hpp"

namespace DREAM
{
    class Solver
    {
    public:
        typedef void (*iteration_finished_func_t)(Simulation *);

        // Matrix scaling applied by Scale()
        enum class ScaleMode
        {
            None,
            Diag,
            Ruiz
        };

    protected:
        FVM::UnknownQuantityHandler *unknowns;
        // List of equations associated with unknowns (owned by the 'EquationSystem')
        std::vector<UnknownQuantityEquation *> *unknown_equations;
        std::vector<len_t> nontrivial_unknowns;

        // Parent equation system
        EquationSystem *eqsys;

        // Mapping from EquationSystem 'unknown_quantity_id' to index
        // in the block matrix representing the system
        std::map<len_t, len_t> unknownToMatrixMapping;

        // Number of rows in any (jacobian) matrix built by
        // this solver (not counting unknowns which should
        // not appear in the matrix)
        len_t matrix_size;

        // Whether or not to provide verbose output
        bool verbose = false;

        bool first_build_constant_term = false;

        // Maximum number of iterations allowed for the external iterator
        len_t extiter_maxiter = 20;

        // Flag indicating which linear solver to use
        enum OptionConstants::linear_solver linearSolver = OptionConstants::LINEAR_SOLVER_LU;
        enum OptionConstants::linear_solver backupSolver = OptionConstants::LINEAR_SOLVER_NONE;

        CollisionQuantityHandler *cqh_hottail, *cqh_runaway;
        RunawayFluid *REFluid;
        IonHandler *ionHandler;

        // Convergence checker for linear solver (GMRES primarily)
        ConvergenceChecker *convChecker = nullptr, *eConvChecker = nullptr;
        DiagonalPreconditioner *diag_prec = nullptr;

        // Row/column scaling A' = L A R applied to the matrix before it is
        // handed to the linear solver (see Scale()). The mode is
        // read once from -dream_scale (none|diag|ruiz, default none).
        // L scales the rows (and the RHS); R scales the columns, so the
        // solution of the scaled system is x' = R^{-1} x and
        // Unscale() multiplies it back by R.
        ScaleMode scaleMode = ScaleMode::None;
        bool scaleModeRead = false;
        Vec scaleL = nullptr, scaleR = nullptr;
        FVM::MatrixInverter *inverter = nullptr;
        ExternalIterator *extiter = nullptr;

        // Main matrix inverter to use
        FVM::MatrixInverter *mainInverter = nullptr;
        // Robust backup inverter to use if necessary
        FVM::MatrixInverter *backupInverter = nullptr;

        SPIHandler *SPI;
        BootstrapCurrent *bootstrap = nullptr;

        len_t Nhot;
        len_t Nre;
        // Number of radial cells of the kinetic unknowns (radial block Jacobi)
        len_t Nr = 1;

        // If true, BuildMatrix() ignores every operator that is applied to
        // an unknown which is not in the matrix, instead of moving it to
        // the right-hand side. Set by the kinetic-only initialisation.
        bool dropNonMatrixTerms = false;

        // If true, the solution of the next Solve() is gathered on every
        // rank (needed to save the step to the output). If false, every
        // rank only updates the rows it owns: no communication. Set by
        // EquationSystem before every step (true only on save steps).
        bool gatherSolution = true;

        /*FVM::DurationTimer
            timerTot, timerCqh, timerREFluid, timerRebuildTerms;*/
        FVM::TimeKeeper *solver_timeKeeper;
        len_t timerTot, timerCqh, timerREFluid, timerSPIHandler, timerRebuildTerms;

        virtual void initialize_internal(const len_t, std::vector<len_t> &) {}

        std::vector<iteration_finished_func_t> callbacks_iterationFinished;

    public:
        Solver(
            FVM::UnknownQuantityHandler *, std::vector<UnknownQuantityEquation *> *,
            EquationSystem *, const bool verbose = false,
            enum OptionConstants::linear_solver ls = OptionConstants::LINEAR_SOLVER_LU,
            enum OptionConstants::linear_solver bk = OptionConstants::LINEAR_SOLVER_NONE);
        virtual ~Solver();

        void SetGatherSolution(const bool g) { this->gatherSolution = g; }

        void BuildJacobian(const real_t, const real_t, FVM::BlockMatrix *);
        void BuildMatrix(const real_t, const real_t, FVM::BlockMatrix *, real_t *);
        void BuildMatrixTransientAdvectionDiffusion(const real_t, const real_t, FVM::BlockMatrix *, real_t *);
        void BuildVector(const real_t, const real_t, real_t *, FVM::BlockMatrix *);
        void RebuildTerms(const real_t, const real_t);
        void RebuildTermsTransientAdvectionDiffusion(const real_t, const real_t);
        // Public so that tests can reproduce the first collision rebuild
        void SetCollisionQuantityLocalRange();

        // The equation-system matrix (nullptr if the solver has none)
        virtual FVM::BlockMatrix *GetMatrix() { return nullptr; }

        void CalculateNonTrivial2Norm(const real_t *, real_t *);

        ConvergenceChecker *GetConvergenceChecker() { return convChecker; }
        len_t GetMatrixSize() { return this->matrix_size; }

        // virtual const real_t *GetSolution() const = 0;
        virtual void Initialize(const len_t, std::vector<len_t> &);
        std::vector<len_t> GetNonTrivials() { return this->nontrivial_unknowns; }

        void IterationFinished();
        void RegisterCallback_IterationFinished(iteration_finished_func_t);

        virtual void SetCollisionHandlers(
            CollisionQuantityHandler *cqh_hottail,
            CollisionQuantityHandler *cqh_runaway,
            RunawayFluid *REFluid)
        {
            this->cqh_hottail = cqh_hottail;
            this->cqh_runaway = cqh_runaway;
            this->REFluid = REFluid;
        }

        virtual void SetSPIHandler(SPIHandler *SPI) { this->SPI = SPI; }
        virtual void SetBootstrap(BootstrapCurrent *bootstrap)
        {
            this->bootstrap = bootstrap;
        }

        virtual void SetIonHandler(IonHandler *ih)
        {
            this->ionHandler = ih;
        }
        virtual void SetInitialGuess(const real_t *) = 0;
        virtual void Solve(const real_t t, const real_t dt) = 0;

        static void BuildScaling(Mat A, ScaleMode mode, Vec L, Vec R);

        void Scale(FVM::Matrix *, Vec);
        void Unscale(Vec);
        bool Verbose() const { return this->verbose; }

        virtual void PrintTimings() = 0;
        void PrintTimings_rebuild();
        virtual void SaveTimings(SFile *, const std::string &path = "") = 0;
        void SaveTimings_rebuild(SFile *, const std::string &path = "");

        FVM::MatrixInverter *ConstructLinearSolver(const len_t, enum OptionConstants::linear_solver);
        void SetConvergenceChecker(ConvergenceChecker *);
        void SetExternalIteratorConvergenceChecker(ConvergenceChecker *);
        void SetExternalIterator(ExternalIterator *);
        void SetExternalIteratorMaxIterations(const len_t i) { this->extiter_maxiter = i; }
        void SetPreconditioner(DiagonalPreconditioner *);
        void SelectLinearSolver(const len_t);

        virtual void SwitchToBackupInverter();
        void SwitchToMainInverter();

        virtual void WriteDataSFile(SFile *, const std::string &);
    };

    class SolverException : public DREAM::FVM::FVMException
    {
    public:
        template <typename... Args>
        SolverException(const std::string &msg, Args &&...args)
            : FVMException(msg, std::forward<Args>(args)...)
        {
            AddModule("Solver");
        }
    };
}

#endif /*_DREAM_SOLVER_HPP*/
