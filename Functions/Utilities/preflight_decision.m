% Builds a family eligibility decision without throwing for expected incompatibilities.
function decision = preflight_decision(eligible,identifier,message)

    decision = struct('Eligible',logical(eligible),'Identifier',string(identifier),'Message',string(message));

end
