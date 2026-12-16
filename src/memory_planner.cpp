#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <fideslib.hpp>
#include <mutex>
#include <optional>
#include <thread>

namespace py = pybind11;
using namespace fideslib;
using CC = CryptoContextImpl<DCRTPoly>;

namespace {
constexpr auto nogil = py::call_guard<py::gil_scoped_release>();

// Begin only on entry. The native guard owns the execution token, so an
// exception cannot close a different segment started after an explicit abort.
class PythonExecution {
	std::shared_ptr<CC> context;
	std::string name;
	std::mutex mutex;
	std::thread::id owner;
	std::optional<ExecutionScope> scope;

  public:
	PythonExecution(std::shared_ptr<CC> cc, std::string name) : context(std::move(cc)), name(std::move(name)) {}

	PythonExecution& enter() {
		std::lock_guard lock(mutex);
		if (scope)
			throw std::logic_error("Execution scope already entered");
		scope.emplace(context->Execution(name));
		owner = std::this_thread::get_id();
		return *this;
	}

	void exit(py::handle type, py::handle, py::handle) {
		const bool commit = type.is_none();
		py::gil_scoped_release release;
		std::lock_guard lock(mutex);
		if (!scope || owner != std::this_thread::get_id())
			throw std::logic_error("Exit the execution scope on its entering thread");
		auto active = std::move(*scope);
		scope.reset();
		if (commit)
			active.Finish();
		// Destruction aborts on exception. Returning None propagates it to Python.
	}
};

auto execution(std::shared_ptr<CC> cc, const std::string& name) {
	return std::make_unique<PythonExecution>(std::move(cc), name);
}
} // namespace

void BindMemoryPlanner(py::module_& m, py::class_<CC, std::shared_ptr<CC>>& cc) {
	py::enum_<PlannerMode>(m, "PlannerMode")
		.value("Trace", PlannerMode::Trace)
		.value("NextUse", PlannerMode::NextUse)
		.value("Prefetch", PlannerMode::Prefetch);

	constexpr PlannerOptions defaults{};
	py::class_<PlannerOptions>(m, "PlannerOptions", "Prefetch limits in graph steps and bytes. Options are copied on enable.")
		.def(py::init([](size_t lookahead, size_t maxInFlightBytes, bool rotationKeys, bool bootstrapBlocks,
						 bool plaintexts, bool ciphertexts, size_t maxPinnedBytes, bool profileWorkspace,
						 bool reuseWorkspace, bool autoBindOperands) {
			// Bind by name so an older native checkout cannot shift positional fields.
			return PlannerOptions{ .lookahead = lookahead, .maxInFlightBytes = maxInFlightBytes,
				.rotationKeys = rotationKeys, .bootstrapBlocks = bootstrapBlocks, .plaintexts = plaintexts,
				.ciphertexts = ciphertexts, .maxPinnedBytes = maxPinnedBytes, .profileWorkspace = profileWorkspace,
				.reuseWorkspace = reuseWorkspace, .autoBindOperands = autoBindOperands };
		}), py::kw_only(), py::arg("lookahead") = defaults.lookahead,
			 py::arg("maxInFlightBytes") = defaults.maxInFlightBytes, py::arg("rotationKeys") = defaults.rotationKeys,
			 py::arg("bootstrapBlocks") = defaults.bootstrapBlocks, py::arg("plaintexts") = defaults.plaintexts,
			 py::arg("ciphertexts") = defaults.ciphertexts, py::arg("maxPinnedBytes") = defaults.maxPinnedBytes,
			 py::arg("profileWorkspace") = defaults.profileWorkspace, py::arg("reuseWorkspace") = defaults.reuseWorkspace,
			 py::arg("autoBindOperands") = defaults.autoBindOperands)
		.def_readwrite("lookahead", &PlannerOptions::lookahead)
		.def_readwrite("maxInFlightBytes", &PlannerOptions::maxInFlightBytes)
		.def_readwrite("rotationKeys", &PlannerOptions::rotationKeys)
		.def_readwrite("bootstrapBlocks", &PlannerOptions::bootstrapBlocks)
		.def_readwrite("plaintexts", &PlannerOptions::plaintexts)
		.def_readwrite("ciphertexts", &PlannerOptions::ciphertexts)
		.def_readwrite("maxPinnedBytes", &PlannerOptions::maxPinnedBytes)
		.def_readwrite("profileWorkspace", &PlannerOptions::profileWorkspace)
		.def_readwrite("reuseWorkspace", &PlannerOptions::reuseWorkspace)
		.def_readwrite("autoBindOperands", &PlannerOptions::autoBindOperands);

	py::class_<CacheMemoryStats>(m, "CacheMemoryStats")
		.def_property_readonly("limitBytes", [](const CacheMemoryStats& stats) -> std::optional<size_t> {
			return stats.limitBytes == SIZE_MAX ? std::nullopt : std::optional<size_t>(stats.limitBytes);
		})
		.def_readonly("residentBytes", &CacheMemoryStats::residentBytes)
		.def_readonly("pinnedBytes", &CacheMemoryStats::pinnedBytes)
		.def_readonly("unevictableBytes", &CacheMemoryStats::unevictableBytes)
		.def_readonly("budgetExcess", &CacheMemoryStats::budgetExcess)
		.def_readonly("hostSnapshotBytes", &CacheMemoryStats::hostSnapshotBytes)
		.def_readonly("pinnedHostBytes", &CacheMemoryStats::pinnedHostBytes)
		.def_readonly("h2dTransfers", &CacheMemoryStats::h2dTransfers)
		.def_readonly("h2dBytes", &CacheMemoryStats::h2dBytes)
		.def_readonly("d2hTransfers", &CacheMemoryStats::d2hTransfers)
		.def_readonly("d2hBytes", &CacheMemoryStats::d2hBytes)
		.def_readonly("prefetches", &CacheMemoryStats::prefetches);

	py::class_<MemoryStats>(m, "MemoryStats")
		.def_property_readonly("budgetBytes", [](const MemoryStats& stats) -> std::optional<size_t> {
			return stats.budgetBytes == SIZE_MAX ? std::nullopt : std::optional<size_t>(stats.budgetBytes);
		})
		.def_readonly("rotationKeys", &MemoryStats::rotationKeys)
		.def_readonly("bootstrap", &MemoryStats::bootstrap)
		.def_readonly("plaintexts", &MemoryStats::plaintexts)
		.def_readonly("ciphertexts", &MemoryStats::ciphertexts)
		.def_readonly("safetyMarginBytes", &MemoryStats::safetyMarginBytes)
		.def_readonly("residentBytes", &MemoryStats::residentBytes)
		.def_readonly("fixedBytes", &MemoryStats::fixedBytes)
		.def_readonly("auxiliaryPoolBytes", &MemoryStats::auxiliaryPoolBytes)
		.def_readonly("allocatorLiveBytes", &MemoryStats::allocatorLiveBytes)
		.def_readonly("slabReservedBytes", &MemoryStats::slabReservedBytes)
		.def_readonly("slabIdleBytes", &MemoryStats::slabIdleBytes)
		.def_readonly("trackedBytes", &MemoryStats::trackedBytes)
		.def_readonly("peakTrackedBytes", &MemoryStats::peakTrackedBytes)
		.def_readonly("budgetExcess", &MemoryStats::budgetExcess)
		.def_readonly("peakBudgetExcess", &MemoryStats::peakBudgetExcess)
		.def_readonly("peakExcessFixedBytes", &MemoryStats::peakExcessFixedBytes)
		.def_readonly("peakExcessEntryBytes", &MemoryStats::peakExcessEntryBytes)
		.def_readonly("peakExcessGrowthBytes", &MemoryStats::peakExcessGrowthBytes)
		.def_readonly("peakExcessTemporaryBytes", &MemoryStats::peakExcessTemporaryBytes)
		.def_readonly("overBudgetOperations", &MemoryStats::overBudgetOperations)
		.def_readonly("maxAdmissionShortfallBytes", &MemoryStats::maxAdmissionShortfallBytes)
		.def_readonly("peakWorkingSetBytes", &MemoryStats::peakWorkingSetBytes)
		.def_readonly("peakTemporaryBytes", &MemoryStats::peakTemporaryBytes)
		.def_readonly("hostSnapshotBytes", &MemoryStats::hostSnapshotBytes)
		.def_readonly("stagingHostBytes", &MemoryStats::stagingHostBytes)
		.def_readonly("pinnedHostBytes", &MemoryStats::pinnedHostBytes)
		.def_readonly("h2dTransfers", &MemoryStats::h2dTransfers)
		.def_readonly("h2dBytes", &MemoryStats::h2dBytes)
		.def_readonly("d2hTransfers", &MemoryStats::d2hTransfers)
		.def_readonly("d2hBytes", &MemoryStats::d2hBytes)
		.def_readonly("peakOperation", &MemoryStats::peakOperation)
		.def_readonly("peakExcessOperation", &MemoryStats::peakExcessOperation)
		.def_readonly("workingSetOperation", &MemoryStats::workingSetOperation);

	py::class_<PlannerCounters>(m, "PlannerCounters")
		.def_readonly("requests", &PlannerCounters::requests)
		.def_readonly("hits", &PlannerCounters::hits)
		.def_readonly("pendingRequests", &PlannerCounters::pendingRequests)
		.def_readonly("loads", &PlannerCounters::loads)
		.def_readonly("loadedBytes", &PlannerCounters::loadedBytes)
		.def_readonly("evictions", &PlannerCounters::evictions)
		.def_readonly("prefetches", &PlannerCounters::prefetches)
		.def_readonly("prefetchedBytes", &PlannerCounters::prefetchedBytes)
		.def_readonly("rotationPrefetches", &PlannerCounters::rotationPrefetches)
		.def_readonly("bootstrapPrefetches", &PlannerCounters::bootstrapPrefetches)
		.def_readonly("plaintextPrefetches", &PlannerCounters::plaintextPrefetches)
		.def_readonly("ciphertextPrefetches", &PlannerCounters::ciphertextPrefetches)
		.def_readonly("asyncOffloads", &PlannerCounters::asyncOffloads)
		.def_readonly("downloadedBytes", &PlannerCounters::downloadedBytes)
		.def_readonly("readyPrefetches", &PlannerCounters::readyPrefetches)
		.def_readonly("latePrefetches", &PlannerCounters::latePrefetches)
		.def_readonly("unusedPrefetches", &PlannerCounters::unusedPrefetches)
		.def_readonly("unusedBytes", &PlannerCounters::unusedBytes)
		.def_readonly("budgetSkips", &PlannerCounters::budgetSkips)
		.def_readonly("synchronizedEvictions", &PlannerCounters::synchronizedEvictions)
		.def_readonly("readerStreamWaits", &PlannerCounters::readerStreamWaits)
		.def_readonly("transferHostWaits", &PlannerCounters::transferHostWaits)
		.def_readonly("workspaceAllocations", &PlannerCounters::workspaceAllocations)
		.def_readonly("workspaceReuses", &PlannerCounters::workspaceReuses)
		.def_readonly("globalEvictions", &PlannerCounters::globalEvictions);

	py::class_<MemoryPlannerStats>(m, "MemoryPlannerStats")
		.def_readonly("last", &MemoryPlannerStats::last)
		.def_readonly("total", &MemoryPlannerStats::total)
		.def_readonly("executions", &MemoryPlannerStats::executions)
		.def_readonly("divergences", &MemoryPlannerStats::divergences)
		.def_readonly("generation", &MemoryPlannerStats::generation)
		.def_readonly("replayed", &MemoryPlannerStats::replayed)
		.def_readonly("complete", &MemoryPlannerStats::complete)
		.def_readonly("reusedTransferPlan", &MemoryPlannerStats::reusedTransferPlan)
		.def_readonly("fallback", &MemoryPlannerStats::fallback)
		.def_readonly("effectiveMode", &MemoryPlannerStats::effectiveMode)
		.def_readonly("peakInFlightBytes", &MemoryPlannerStats::peakInFlightBytes)
		.def_readonly("peakWorkspaceBytes", &MemoryPlannerStats::peakWorkspaceBytes)
		.def_readonly("unmanagedBytes", &MemoryPlannerStats::unmanagedBytes)
		.def_readonly("peakPlannedBytes", &MemoryPlannerStats::peakPlannedBytes)
		.def_readonly("peakBudgetExcess", &MemoryPlannerStats::peakBudgetExcess);

	py::class_<PythonExecution>(m, "ExecutionScope")
		.def("__enter__", &PythonExecution::enter, py::return_value_policy::reference_internal, nogil)
		.def("__exit__", &PythonExecution::exit, py::arg("exc_type"), py::arg("exc_value"), py::arg("traceback"));

	cc.def("SetVRAMBudget", [](CC& cc, std::optional<size_t> bytes, size_t margin) {
			cc.SetVRAMBudget(bytes.value_or(SIZE_MAX), margin);
		}, py::arg("bytes"), py::arg("safetyMargin") = 0, nogil)
		.def("GetVRAMBudget", [](const CC& cc) -> std::optional<size_t> {
			const size_t bytes = cc.GetVRAMBudget();
			return bytes == SIZE_MAX ? std::nullopt : std::optional<size_t>(bytes);
		}, nogil)
		.def("GetVRAMSafetyMargin", &CC::GetVRAMSafetyMargin, nogil)
		.def("GetMemoryStats", &CC::GetMemoryStats, "Snapshot of cache, transfer and allocator statistics on one GPU.", nogil)
		.def("ResetMemoryStats", &CC::ResetMemoryStats, "Reset peaks and traffic without flushing the caches.", nogil)
		.def("EnableMemoryPlanner", [](CC& cc, PlannerMode mode, std::optional<PlannerOptions> options) {
			cc.EnableMemoryPlanner(mode, options.value_or(PlannerOptions{}));
		}, py::arg("mode") = PlannerMode::Prefetch, py::arg("options") = py::none(), nogil)
		.def("DisableMemoryPlanner", &CC::DisableMemoryPlanner, nogil)
		.def("ClearExecutionPlans", &CC::ClearExecutionPlans, nogil)
		.def("BindPlannerPlaintext", &CC::BindPlannerPlaintext, py::arg("role"), py::arg("plaintext"), nogil)
		.def("BindPlannerCiphertext", &CC::BindPlannerCiphertext, py::arg("role"), py::arg("ciphertext"), nogil)
		.def("BindPlannerIntermediate", &CC::BindPlannerIntermediate, py::arg("role"), py::arg("ciphertext"), nogil)
		.def("UnbindPlannerOperand", &CC::UnbindPlannerOperand, py::arg("role"), nogil)
		.def("BeginExecution", &CC::BeginExecution, py::arg("name"), nogil)
		.def("EndExecution", &CC::EndExecution, nogil)
		.def("AbortExecution", &CC::AbortExecution, nogil)
		.def("Execution", &execution, py::arg("name"), "Record or replay a segment. An exception discards the partial trace.")
		.def("execution", &execution, py::arg("name"), "Alias for Execution.")
		.def("GetMemoryPlannerStats", &CC::GetMemoryPlannerStats, py::arg("name"), nogil)
		.def("ExportExecutionTrace", &CC::ExportExecutionTrace, py::arg("name"), py::arg("path"), nogil)
		.def("ExportExecutionTrace", [](const CC& cc, const std::string& name, const std::filesystem::path& path) {
			cc.ExportExecutionTrace(name, path.string());
		}, py::arg("name"), py::arg("path"), nogil)
		.def("GetRotationKeyCacheInFlightBytes", &CC::GetRotationKeyCacheInFlightBytes, nogil);
}
