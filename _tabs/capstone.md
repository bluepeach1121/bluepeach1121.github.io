---
layout: page
title: Capstone
icon: fas fa-plane
order: 5
toc: true
---

# Flight Data Recording Pallet

ENGR 499 Engineering Capstone, 2026 to 2027

University of British Columbia, Okanagan  
Electrical Engineering

> Project status: Research and conceptual design

## Project Overview

Aircraft flight testing requires reliable measurements of aircraft motion to support engineering analysis and development. Conventional instrumentation may require aircraft modifications, which can increase installation complexity, cost, and regulatory effort.

Our multidisciplinary capstone team is developing a portable, self contained flight data recording system that collects inertial measurements without requiring permanent modifications to the aircraft.

![System architecture](/assets/img/capstone/figure1.png)
*Figure 1. Conceptual system architecture of the proposed flight data recorder.*

## Project Objectives

The primary objective is to develop a compact, reliable, and independently powered flight data recorder.

The system is intended to:

- Record three axis acceleration and angular velocity
- Operate independently of existing aircraft systems
- Store measurements locally for post flight analysis
- Minimize operational complexity
- Address electromagnetic and mechanical safety considerations

## Design Process

### Problem Definition and Background Research

The project began with understanding the operational requirements of a portable flight data recording system. Unlike conventional electronics projects, developing equipment intended for use in an aircraft introduces additional considerations relating to electromagnetic interference, equipment restraint, material flammability, and operational safety.

I contributed to the initial regulatory research, investigating aviation standards and their implications for the proposed system. This helped establish the constraints within which our engineering decisions would be made.

### Concept Development

Our team initially explored three project directions:

- A minimum viable logger focused on simplicity and reliability.
- A compliance driven system focused on safety and operational considerations.
- A more comprehensive system incorporating additional sensing capabilities.

Following discussions with our industry partner, the team adopted a minimum viable product approach. This allows us to prioritise essential functionality, reduce integration complexity, and dedicate more time to verification before introducing additional features.

### Design Evolution

The project has progressed from broad functional requirements towards more specific subsystem decisions. Throughout this process, our team has evaluated alternatives based on accuracy, reliability, cost, manufacturability, and operational safety.

Rather than treating each subsystem independently, we have had to consider how individual decisions affect the overall system.

![Project timeline](/assets/img/capstone/project-timeline.png){: width="550" }
*Figure 2. Progression of the project from initial research and problem definition to conceptual design, with prototype development and validation planned for the following term.*


## My Contributions

### Background in Radio Frequency Engineering

Before beginning this project, I had gained experience with radio frequency systems during a research co-op, where I worked with HackRF and other software defined radios to develop a low cost RF scanning system.

While my previous experience primarily involved detecting and analysing radio frequency signals, this project required me to approach RF engineering from a different perspective: understanding how electronic equipment generates electromagnetic interference and how an enclosure can help mitigate it.

### Electromagnetic Compatibility and Regulatory Research

My primary responsibility within the team is enclosure design and radio frequency shielding.

Electronic components such as microcontrollers, digital communication interfaces, and voltage regulators can generate unintended electromagnetic emissions. In an aviation environment, these emissions must be considered alongside the potential effects of external interference on the recording system itself.

I investigated shielding materials, electrical continuity, enclosure construction, and aviation standards relevant to electromagnetic compatibility.

Aviation standards have been among the most significant constraints on the design. The enclosure must be considered not only as a means of protecting the electronics, but also as part of a system intended to operate safely within an aircraft.

### Enclosure Material Selection

Our initial design direction favoured a CNC machined aluminium enclosure because of its mechanical strength, durability, and conductive properties.

However, the design process required us to consider whether these advantages justified the additional fabrication cost and weight. I evaluated three potential enclosure construction approaches:

- Plastic with a conductive copper coating.
- CNC machined aluminium.
- Assembled aluminium panels.

![Material comparison](/assets/img/capstone/material-comparison.png)
*Figure 3. Qualitative assessment of the enclosure alternatives, illustrating the trade-offs between cost, weight, shielding properties, and fabrication. The comparison represents preliminary engineering judgement rather than experimentally verified performance.*

The current design direction is towards a plastic enclosure with a conductive copper coating. This approach offers the potential for lower fabrication costs, reduced weight, and easier modification during prototype development.

However, it introduces challenges relating to coating durability, electrical continuity, and material suitability. The proposed approach therefore remains subject to further evaluation and experimental verification.

### Engineering Challenges

One of the most significant challenges has been balancing the practical benefits of different enclosure materials against the constraints imposed by the aviation environment.

A conductive material alone does not guarantee effective electromagnetic shielding. Discontinuities at seams, openings, and enclosure joints can reduce shielding effectiveness.

For the proposed coated plastic enclosure, maintaining the continuity and durability of the conductive layer will be important.

The intended verification approach involves comparing electromagnetic emissions from shielded and unshielded electronics using appropriate RF measurement equipment. This will allow us to assess the effectiveness of the enclosure rather than relying solely on its theoretical material properties.

This process has highlighted the importance of distinguishing between a promising design concept and a design whose performance has been demonstrated experimentally.


## Testing and Validation

The proposed verification process progresses from individual subsystem testing to integrated system testing.

Planned activities include:

- Sensor functionality and calibration testing
- Recording duration and data integrity testing
- Electromagnetic shielding evaluation
- Mechanical mounting and vibration testing
- Controlled field testing

These tests will help determine whether the prototype satisfies its functional and operational requirements.

## Current Progress

The first phase of the project has established the problem scope, design requirements, evaluation criteria, conceptual alternatives, and preliminary testing strategy.

The next phase will focus on detailed design, component procurement, prototype development, system integration, and experimental validation.

## Skills Developed

Through this capstone project, I have developed skills in:

- Engineering research and technical documentation
- Electromagnetic compatibility analysis
- Engineering material selection
- Requirements driven design
- Technical decision making
- Multidisciplinary collaboration
- Risk assessment and verification planning

## Reflection on My Learning

This project has helped me understand that engineering design is an iterative process grounded in research, trade off analysis, and verification planning. It has also highlighted the importance of clear technical communication and careful decision making when multiple constraints must be satisfied at once.

My work on the enclosure and RF shielding aspects of the project has strengthened my ability to translate technical research into practical design choices. It has also helped me think more carefully about safety, reliability, and the broader responsibilities of engineering in real world applications.

*This portfolio documents my individual learning and contributions to an ongoing multidisciplinary engineering capstone project.*
