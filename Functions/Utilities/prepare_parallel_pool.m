function pool = prepare_parallel_pool(parallel_profile,workers)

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

    if (~automatic_workers && workers > cluster.NumWorkers)
        error('SystemicRisk:InvalidWorkerCount','The requested worker count exceeds the cluster capacity.');
    end

    pool = gcp('nocreate');

    if (~isempty(pool))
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