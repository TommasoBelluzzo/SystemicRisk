% Resolves the requested worker count and prepares a compatible process pool.
%
% [NOTES]
% An empty pool denotes serial fallback. Recovery requires the original exact count.

function pool = prepare_parallel_pool(parallel_profile,workers,exact_workers)

    arguments
        parallel_profile
        workers
        exact_workers = false
    end

    pool = [];

    if (~exact_workers && isequal(workers,1))
        return;
    end

    if (isempty(which('gcp')) || ~license('test','Distrib_Computing_Toolbox'))
        error('SystemicRisk:ParallelUnavailable','Parallel execution requires Parallel Computing Toolbox.');
    end

    if (parallel_profile == "auto")
        parallel_profile = string(parallel.defaultProfile());
    end

    if (strcmpi(parallel_profile,"Threads"))
        error('SystemicRisk:UnsupportedParallelPool','Parallel execution requires a process-based parallel pool.');
    end

    cluster = parcluster(char(parallel_profile));
    automatic_workers = isstring(workers);

    capacity = cluster.NumWorkers;

    if (capacity < 1)
        error('SystemicRisk:InvalidWorkerCount','The cluster has no configured worker capacity.');
    end

    if (~exact_workers && ~automatic_workers)
        if (workers == -1)
            workers = capacity;
        elseif (workers < -1)
            workers = max(1,capacity + 1 + workers);
        else
            workers = min(workers,capacity);
        end
    end

    if (~exact_workers && (capacity == 1 || (~automatic_workers && workers == 1)))
        return;
    end

    if (~automatic_workers && (workers < 1 || workers > capacity))
        error('SystemicRisk:InvalidWorkerCount','The requested worker count exceeds the cluster capacity.');
    end

    pool = gcp('nocreate');

    if (~isempty(pool))
        if (~exact_workers && automatic_workers && ~isa(pool,'parallel.ThreadPool') && pool.Connected && strcmp(pool.Cluster.Profile,cluster.Profile) && pool.NumWorkers == 1)
            pool = [];
            return;
        end

        if (pool.Busy)
            error('SystemicRisk:ParallelPoolBusy','The existing parallel pool is currently busy.');
        end

        if (isa(pool,'parallel.ThreadPool') || ~pool.Connected || ~strcmp(pool.Cluster.Profile,cluster.Profile) || (~automatic_workers && pool.NumWorkers ~= workers))
            delete(pool);
            pool = [];
        end
    end

    if (isempty(pool))
        if (automatic_workers)
            pool = parpool(cluster);
        else
            pool = parpool(cluster,workers);
        end

        if (isa(pool,'parallel.ThreadPool'))
            delete(pool);
            error('SystemicRisk:UnsupportedParallelPool','Parallel execution requires a process-based parallel pool.');
        end
    else
        updateAttachedFiles(pool);
    end

end