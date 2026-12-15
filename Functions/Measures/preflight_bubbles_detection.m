function decision = preflight_bubbles_detection(dataset,settings)

    decision = preflight_decision(true,"","");

    if (~isfield(dataset,'Prices'))
        decision = preflight_decision(false,"SystemicRisk:InvalidBubblesDetectionDataset","Bubbles Detection requires prices.");
        return;
    end

    [t,n] = size(dataset.Returns);
    offsets = get_distress_offsets(dataset.Dates,dataset.DefaultDates);
    lengths = repmat(t,1,n);
    present = ~isnan(offsets);
    lengths(present) = offsets(present) - 1;
    mbd = settings.MinBubbleDuration;

    if (isstring(mbd))
        mbd = NaN;
    end

    for i = 1:n
        len = lengths(i);
        r0 = 0.01 + (1.8 / sqrt(max(len,1)));
        w = floor(r0 * len);

        if (w <= 2 * settings.MaxLag + 3 || len < w || (~isnan(mbd) && mbd > ceil(0.2 * len)))
            decision = preflight_decision(false,"SystemicRisk:InvalidBubblesDetectionDataset",sprintf('Firm %d has insufficient pre-default observations for the configured ADF lag or bubble duration.',i));
            return;
        end

        p = dataset.Prices(1:len,i);

        if (all(p == p(1)))
            decision = preflight_decision(false,"SystemicRisk:InvalidBubblesDetectionDataset",sprintf('Firm %d requires nonconstant pre-default prices.',i));
            return;
        end
    end

end
