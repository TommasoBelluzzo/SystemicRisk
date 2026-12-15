function verify_preflight_rejection(test_case,decision,identifier)

    verifyFalse(test_case,decision.Eligible);
    verifyEqual(test_case,decision.Identifier,identifier);
    verifyNotEmpty(test_case,decision.Message);

end
